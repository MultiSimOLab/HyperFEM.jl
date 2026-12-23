# TransientModel with constraints between dofs (hanging nodes): patch tests in time on a mesh whose hanging edges
# reach the moving Dirichlet boundary. The exact solutions are in the space and in the scheme, so the error is
# round-off; the state, the velocity and the acceleration satisfy the constraints with their own Dirichlet values.
using Gridap, Gridap.FESpaces
using HyperFEM
using HyperFEM.ComputationalModels: field, ∂t, δfield, δ∂t
# the schemes by their HyperFEM names (Gridap.ODEs, loaded by another test file, exports a `Newmark` too)
const TCS = HyperFEM.ComputationalModels
using LinearAlgebra
using Test

const TC_BACKENDS = Tuple(Symbol.(strip.(split(get(ENV, "HYPERFEM_TEST_BACKENDS", "lazy,compiled"), ","))))
:compiled in TC_BACKENDS && @eval using HyperFEMKernels

function tc_forest(levels)
  forest = MeshForest(CartesianDiscreteModel((0, 1, 0, 1), (4, 4)))
  for _ in 1:levels
    centres = map(x -> sum(x) / length(x), get_cell_coordinates(discrete_model(forest)))
    adapt_mesh!(forest; refine=findall(x -> 0.3 < x[1] < 0.6, centres))
  end
  forest
end

# max |x[s] − Σ w x[m] − Σ w g| over the slaves, with the Dirichlet values g of the vector
tc_violation(xh, c) = tc_violation(get_free_dof_values(xh), get_dirichlet_dof_values(xh), c)
tc_violation(x, g, c) = maximum(enumerate(c.slaves); init=0.0) do (k, s)
  abs(x[s] - sum(w * (m > 0 ? x[m] : g[-m]) for (m, w) in zip(c.masters[k], c.weights[k])))
end

function tc_problem(levels; q)
  forest = tc_forest(levels)
  model = discrete_model(forest)
  dΩ = Measure(Triangulation(model), 2)
  L(x) = 1 + 2x[1] - 3x[2]
  bc = BoundaryConditions(BoundaryCondition("boundary", L, q))
  V = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1), bc, conformity=:H1)
  (; forest, model, dΩ, L, bc, V, c=hanging_constraints(forest, V))
end

tc_nls() = NewtonRaphson(LUSolver(); maxiter=10, atol=1e-13, rtol=1e-12, verbose=0)

@testset "TransientModel with constraints (hanging nodes)" begin
  withenv("HYPERFEM_CHECK_CONSTRAINTS" => "1") do
    # second order, u = t² L(x) (Δu = 0): constant acceleration 2L, exact for the generalized-α family; a₀ solved
    @testset "implicit, second order" begin
      p = tc_problem(2; q=t -> t^2)
      (; dΩ, L, bc, V, c) = p
      res(t) = (u, v) -> ∫(∇(u) ⋅ ∇(v))dΩ - ∫((x -> 2L(x)) * v)dΩ
      jac(t) = (u, du, v) -> ∫(∇(du) ⋅ ∇(v))dΩ
      mass(a, v) = ∫(a * v)dΩ
      for backend in TC_BACKENDS, scheme in (TCS.Newmark(), TCS.GeneralizedAlpha(0.5)), tangent_update in (:iteration, :Δt)
        U = TrialFESpace(V, bc, 0.0)
        m = TransientModel(res, jac, U, V, bc; scheme, mass, nls=tc_nls(), backend, tangent_update,
                           initial_acceleration=:solve, constraints=c)
        worst = Ref(0.0)
        on_converged(xh, xh⁻) = (worst[] = max(worst[], tc_violation(xh, c)))
        x, flag = solve!(m; stepping=TimeStepping(; Δt=0.1, t_end=0.5), on_converged)
        @test flag == 1
        @test worst[] <= 1e-12
        @test norm(x - get_free_dof_values(interpolate(x -> 0.25L(x), U)), Inf) <= 1e-10
        @test tc_violation(get_velocity(m), c) <= 1e-12 && tc_violation(get_acceleration(m), c) <= 1e-12
        @test norm(get_free_dof_values(get_acceleration(m)) - get_free_dof_values(interpolate(x -> 2L(x), U)), Inf) <= 1e-9
      end
    end

    # explicit central differences, rigid acceleration u = ½ a₀ t² with damping: ρ ü + γ u̇ = ρ a₀ + γ a₀ t; lumped
    # (the divisor) and consistent mass; without damping the lumped stage is a division
    @testset "explicit, second order" begin
      a0, γ = 3.0, 0.5
      p = tc_problem(2; q=t -> 0.5a0 * t^2)
      (; dΩ, bc, V, c) = p
      one_(x) = 1.0
      bc = BoundaryConditions(BoundaryCondition("boundary", one_, t -> 0.5a0 * t^2))
      mass(a, v) = ∫(a * v)dΩ
      for backend in TC_BACKENDS, lumping in (true, false), damped in (false, true)
        f(t) = a0 + (damped ? γ * a0 * t : 0.0)
        res(t) = (u, v) -> ∫(∇(u) ⋅ ∇(v))dΩ - ∫(f(t) * v)dΩ
        jac(t) = (u, du, v) -> ∫(∇(du) ⋅ ∇(v))dΩ
        damping = damped ? ((u, v) -> ∫(γ * (u * v))dΩ) : nothing
        U = TrialFESpace(V, bc, 0.0)
        m = TransientModel(res, jac, U, V, bc; scheme=TCS.CentralDifference(), mass, damping, mass_lumping=lumping,
                           nls=tc_nls(), backend, initial_acceleration=:solve, constraints=c)
        lumping && @test minimum(m.caches.op.divisor) > 0
        x, flag = solve!(m; stepping=TimeStepping(; Δt=0.01, t_end=0.05))
        @test flag == 1
        @test norm(x .- 0.5a0 * 0.05^2, Inf) <= 1e-12
        @test norm(get_free_dof_values(get_acceleration(m)) .- a0, Inf) <= 1e-9
        @test tc_violation(get_velocity(m), c) <= 1e-12
      end
      # Dirichlet values that the Taylor expansion of the known field does not follow (cubic): uₙ₊₁ is filled with
      # g(tₙ₊₁) (the lazy backend checks every residual)
      bc3 = BoundaryConditions(BoundaryCondition("boundary", one_, t -> t^3))
      res3(t) = (u, v) -> ∫(∇(u) ⋅ ∇(v))dΩ
      jac3(t) = (u, du, v) -> ∫(∇(du) ⋅ ∇(v))dΩ
      for backend in TC_BACKENDS
        U = TrialFESpace(V, bc3, 0.0)
        m = TransientModel(res3, jac3, U, V, bc3; scheme=TCS.CentralDifference(), mass, mass_lumping=true,
                           nls=tc_nls(), backend, constraints=c)
        x, flag = solve!(m; stepping=TimeStepping(; Δt=0.01, t_end=0.05))
        @test flag == 1 && tc_violation(get_state(m), c) <= 1e-12
      end
    end

    # first order, u = t L(x) (u̇ − Δu = L): BDF(1) on the general level, SDIRK and Theta(½) structured
    @testset "first order" begin
      p = tc_problem(2; q=t -> t)
      (; dΩ, L, bc, V, c) = p
      for backend in TC_BACKENDS
        U = TrialFESpace(V, bc, 0.0)
        resg(ctx) = (u, v) -> ∫(∂t(ctx, u) * v)dΩ + ∫(∇(field(ctx, u)) ⋅ ∇(v))dΩ - ∫(L * v)dΩ
        jacg(ctx) = (u, du, v) -> ∫(δ∂t(ctx, du) * v)dΩ + ∫(∇(δfield(ctx, du)) ⋅ ∇(v))dΩ
        mg = TransientModel(resg, jacg, U, V, bc; scheme=TCS.BDF(1), nls=tc_nls(), backend, constraints=c)
        xg, flag = solve!(mg; stepping=TimeStepping(; Δt=0.1, t_end=0.3))
        @test flag == 1
        @test norm(xg - get_free_dof_values(interpolate(x -> 0.3L(x), U)), Inf) <= 1e-10
        if backend === :compiled          # the matrix-free tangent of the general level, condensed on the fly
          ls = MatrixFreeSolver(; krylov=:gmres, rtol=1e-10, maxiter=500,
                                preconditioner=LaggedAssembled(LUSolver()))
          mf = TransientModel(resg, jacg, TrialFESpace(V, bc, 0.0), V, bc; scheme=TCS.BDF(1), constraints=c,
                              nls=NewtonRaphson(ls; maxiter=10, atol=1e-11, rtol=1e-11),
                              backend=CompiledBackend(jacobian=:matrixfree))
          x, flag = solve!(mf; stepping=TimeStepping(; Δt=0.1, t_end=0.3))
          @test flag == 1 && norm(x - xg, Inf) <= 1e-10
        end
        # Dirichlet values at t = 0 and a zero initial state that does not satisfy them at the slaves: the start fills it
        # (the initial derivative is solved at that state)
        bc1 = BoundaryConditions(BoundaryCondition("boundary", L, t -> 1 + t))
        U1 = TrialFESpace(V, bc1, 0.0)
        m1 = TransientModel(t -> (u, v) -> ∫(∇(u) ⋅ ∇(v))dΩ, t -> (u, du, v) -> ∫(∇(du) ⋅ ∇(v))dΩ, U1, V, bc1;
                            scheme=TCS.BDF(1), mass=(a, v) -> ∫(a * v)dΩ, initial_acceleration=:solve, nls=tc_nls(),
                            backend, constraints=c)
        _, flag = solve!(m1; stepping=TimeStepping(; Δt=0.1, t_end=0.2))
        @test flag == 1 && tc_violation(get_state(m1), c) <= 1e-12
        res(t) = (u, v) -> ∫(∇(u) ⋅ ∇(v))dΩ - ∫(L * v)dΩ
        jac(t) = (u, du, v) -> ∫(∇(du) ⋅ ∇(v))dΩ
        mass(a, v) = ∫(a * v)dΩ
        for scheme in (TCS.SDIRK(2), TCS.Theta(0.5))
          U = TrialFESpace(V, bc, 0.0)
          m = TransientModel(res, jac, U, V, bc; scheme, mass, nls=tc_nls(), backend, constraints=c)
          x, flag = solve!(m; stepping=TimeStepping(; Δt=0.1, t_end=0.3))
          @test flag == 1
          @test norm(x - get_free_dof_values(interpolate(x -> 0.3L(x), U)), Inf) <= 1e-10
        end
      end
    end
  end

  # constraints of a mesh without hanging nodes: the plain model, the same result bit by bit
  @testset "no hanging nodes: the plain model" begin
    p = tc_problem(0; q=t -> t^2)
    (; dΩ, L, bc, V, c) = p
    @test isempty(c.slaves)
    res(t) = (u, v) -> ∫(∇(u) ⋅ ∇(v))dΩ - ∫((x -> 2L(x)) * v)dΩ
    jac(t) = (u, du, v) -> ∫(∇(du) ⋅ ∇(v))dΩ
    mass(a, v) = ∫(a * v)dΩ
    for backend in TC_BACKENDS, (scheme, kw) in ((TCS.CentralDifference(), (; mass_lumping=true)),)
      run(constraints) = begin
        U = TrialFESpace(V, bc, 0.0)
        m = TransientModel(res, jac, U, V, bc; scheme, mass, nls=tc_nls(), backend, constraints, kw...)
        x, _ = solve!(m; stepping=TimeStepping(; Δt=0.01, t_end=0.05))
        copy(x), copy(get_free_dof_values(get_velocity(m))), m
      end
      x1, v1, m1 = run(nothing)
      x2, v2, m2 = run(c)
      @test x1 == x2 && v1 == v2
      @test !(m2.caches.backend isa HyperFEM.ComputationalModels.ConstrainedBackend)
    end
  end
end
