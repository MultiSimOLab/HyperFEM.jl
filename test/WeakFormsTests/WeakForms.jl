using Gridap


@testset "Assembly Jacobian ThermoMechanics" begin
    modelMR = MooneyRivlin3D(λ=3.0, μ1=1.0, μ2=2.0)
    modelT = ThermalModel(Cv=1.0, θr=1.0, α=2.0, κ=1.0)
    law = EntropicElasticityLaw(θr=1.0, γ=0.0)   # f(θ) = θ/θr
    modelTM = ThermoMechModel(modelT, modelMR, law)

    partition = (1, 1, 1)
    pmin = Point(0.0, 0.0, 0.0)
    L = VectorValue(1, 1, 1)
    pmax = pmin + L
    model = CartesianDiscreteModel(pmin, pmax, partition)
    labels = get_face_labeling(model)
    add_tag_from_tags!(labels, "support0", [1, 2, 3, 4, 5, 6, 7, 8])

    order = 1
    reffeu = ReferenceFE(lagrangian, VectorValue{3,Float64}, order)
    reffeθ = ReferenceFE(lagrangian, Float64, order)

    #Define test FESpaces
    Vu = TestFESpace(model, reffeu, labels=labels, conformity=:H1)
    Vθ = TestFESpace(model, reffeθ, labels=labels, conformity=:H1)
    V = MultiFieldFESpace([Vu, Vθ])
    U = V
    #Setup integration
    degree = 2 * order
    Ωₕ = Triangulation(model)
    dΩ = Measure(Ωₕ, 2)

    uh = FEFunction(Vu, zeros(Float64, num_free_dofs(Vu)))
    θ(x) = x[1] - 1.0
    θh = interpolate_everywhere(θ, Vθ)

    kt=Kinematics(Thermo, Solid)
    km=Kinematics(Mechano,Solid)
    k=(km,kt)
    function jach(uh, θh)
        jac((du, dθ), (v, vθ)) = jacobian(modelTM, k,(uh, θh), (du, dθ), (v, vθ), dΩ)
    end
    function jac_mech(uh, θh)
        jac(du, v) = jacobian(modelTM, Mechano, k,(uh, θh), du, v, dΩ)
    end
    function jac_termoh(uh, θh)
        jac(dθ, vθ) = jacobian(modelTM, Thermo,k, dθ, vθ, dΩ)
    end

    jac_ = assemble_matrix(jach(uh, θh), V, V)
    jac_m = assemble_matrix(jac_mech(uh, θh), Vu, Vu)
    jac_t = assemble_matrix(jac_termoh(uh, θh), Vθ, Vθ)


    @test norm(jac_) ≈ 25.6044821500619
    @test jac_[1] ≈ 1.5555555555555538
    @test jac_[end] ≈ 0.33333333333333315
    @test norm(jac_m) ≈ 24.92278198212218
    @test jac_m[1] ≈ 1.5555555555555538
    @test jac_m[end] ≈ 1.8333333333333321
    @test norm(jac_t) ≈ 1.0540925533894592
    @test jac_t[1] ≈ 0.33333333333333304
    @test jac_t[end] ≈ 0.33333333333333315

    # the method with the state (staggered strategy) gives the same thermal Jacobian; it used to compose the
    # conductivity, a Float64, with the fields
    jac_t_state = assemble_matrix((dθ, vθ) -> jacobian(modelTM, Thermo, k, (uh, θh), dθ, vθ, dΩ), Vθ, Vθ)
    @test jac_t_state == jac_t

    # same for the thermo-electro-mechanical model
    modelTEM = ThermoElectroMechModel(modelT, IdealDielectric(ε=4.0), modelMR, law)
    Vφ = TestFESpace(model, reffeθ, labels=labels, conformity=:H1)
    φh = interpolate_everywhere(x -> x[3], Vφ)
    k3 = (km, Kinematics(Electro, Solid), kt)
    jac_tem = assemble_matrix((dθ, vθ) -> jacobian(modelTEM, Thermo, k3, dθ, vθ, dΩ), Vθ, Vθ)
    jac_tem_state = assemble_matrix((dθ, vθ) -> jacobian(modelTEM, Thermo, k3, (uh, φh, θh), dθ, vθ, dΩ), Vθ, Vθ)
    @test jac_tem_state == jac_tem
    @test jac_tem == jac_t


end

@testset "Assembly Jacobian ElectroMechanics" begin
    modelMR = MooneyRivlin3D(λ=3.0, μ1=1.0, μ2=2.0)
    modelID = IdealDielectric(ε=4.0)
    modelelectro = ElectroMechModel(mechano=modelMR, electro=modelID)

    partition = (1, 1, 1)
    pmin = Point(0.0, 0.0, 0.0)
    L = VectorValue(1, 1, 1)
    pmax = pmin + L
    model = CartesianDiscreteModel(pmin, pmax, partition)
    labels = get_face_labeling(model)
    add_tag_from_tags!(labels, "support0", [1, 2, 3, 4, 5, 6, 7, 8])


    order = 1
    reffeu = ReferenceFE(lagrangian, VectorValue{3,Float64}, order)
    reffeφ = ReferenceFE(lagrangian, Float64, order)

    #Define test FESpaces
    Vu = TestFESpace(model, reffeu, labels=labels, conformity=:H1)
    Vφ = TestFESpace(model, reffeφ, labels=labels, conformity=:H1)
    V = MultiFieldFESpace([Vu, Vφ])
    U = V
    #Setup integration
    degree = 2 * order
    Ωₕ = Triangulation(model)
    dΩ = Measure(Ωₕ, 2)

    uh = FEFunction(Vu, zeros(Float64, num_free_dofs(Vu)))
    φ(x) = x[1]
    φh = interpolate_everywhere(φ, Vφ)


    ke=Kinematics(Electro, Solid)
    km=Kinematics(Mechano, Solid)
    k=(km,ke)
    function jach(uh, φh)
        jac((du, dφ), (v, vφ)) = jacobian(modelelectro, k, (uh, φh), (du, dφ), (v, vφ), dΩ)
    end
    function jac_mech(uh, φh)
        jac(du, v) = jacobian(modelelectro, Mechano, k, (uh, φh), du, v, dΩ)
    end
    function jac_elech(uh, φh)
        jac(dφ, vφ) = jacobian(modelelectro, Electro, k, (uh, φh), dφ, vφ, dΩ)
    end

    jac_ = assemble_matrix(jach(uh, φh), V, V)
    jac_m = assemble_matrix(jac_mech(uh, φh), Vu, Vu)
    jac_e = assemble_matrix(jac_elech(uh, φh), Vφ, Vφ)
    
    @test norm(jac_) ≈ 18.934585248125135
    @test jac_[1] ≈ 0.7777777777777775
    @test jac_[end] ≈ -1.3333333333333326

    @test norm(jac_m) ≈ 16.420402846143244
    @test jac_m[1] ≈ 0.7777777777777775
    @test jac_m[end] ≈ 2.1111111111111094

    @test norm(jac_e) ≈ 4.216370213557837
    @test jac_e[1] ≈ -1.3333333333333321
    @test jac_e[end] ≈ -1.3333333333333326


end

@testset "FlexoElectroMechanics: jacobian of the residual" begin
  # monolithic forms in 2D: the assembled jacobian is the derivative of the residual (all nine blocks) and symmetric
  material = FlexoElectroModel(mechano=MooneyRivlin2D(λ=3.0, μ1=1.0, μ2=2.0), electro=IdealDielectric2D(ε=1.3),
                               κ=2.5, μ=3.0, ℓ=0.4, ν=0.7)
  kine = (Kinematics(Mechano, Solid), Kinematics(Electro, Solid), Kinematics(Micromorphic, Solid))
  model = CartesianDiscreteModel((0, 1, 0, 1), (2, 2))
  dΩ = Measure(Triangulation(model), 4)
  Vu = TestFESpace(model, ReferenceFE(lagrangian, VectorValue{2,Float64}, 2), conformity=:H1)
  Vφ = TestFESpace(model, ReferenceFE(lagrangian, Float64, 2), conformity=:H1)
  Vχ = TestFESpace(model, ReferenceFE(lagrangian, TensorValue{2,2,Float64,4}, 1), conformity=:H1)
  X = MultiFieldFESpace([Vu, Vφ, Vχ])
  x = 0.05 .* sin.(1.3 .* (1:num_free_dofs(X)))
  dx = cos.(0.7 .* (1:num_free_dofs(X)))
  r(x) = assemble_vector(y -> residual(material, kine, FEFunction(X, x), y, dΩ), X)
  K = assemble_matrix((dxh, y) -> jacobian(material, kine, FEFunction(X, x), dxh, y, dΩ), X, X)
  h = 1e-6
  Kdx = (r(x + h * dx) - r(x - h * dx)) / (2h)
  @test norm(K * dx - Kdx) / norm(Kdx) < 1e-6
  @test norm(K - K') / norm(K) < 1e-12
end

@testset "Micromorphic kinematics: index order of 𝔾" begin
  # χᵢⱼ = aᵢⱼₖ Xₖ gives 𝔾 = a and g = 𝔾:I with gᵢ = aᵢⱼⱼ (a permutation of 𝔾 passes the jacobian test, not this one)
  Fbar, 𝔾 = get_Kinematics(Kinematics(Micromorphic, Solid))
  for D in (2, 3)
    a = ThirdOrderTensorValue{D,D,D,Float64}(ntuple(n -> sin(1.3n), D^3))
    χ(X) = TensorValue{D,D,Float64,D^2}(ntuple(n -> sum(a[(n-1)%D+1, (n-1)÷D+1, k] * X[k] for k in 1:D), D^2))
    model = CartesianDiscreteModel(ntuple(i -> isodd(i) ? 0 : 1, 2D), ntuple(_ -> 2, D))
    χh = interpolate(χ, TestFESpace(model, ReferenceFE(lagrangian, TensorValue{D,D,Float64,D^2}, 1), conformity=:H1))
    G = (𝔾 ∘ ∇(χh))(Point(ntuple(_ -> 0.3, D)))
    @test norm(G - a) < 1e-12
    @test norm(HyperFEM.PhysicalModels.micro_divergence(G) - VectorValue(ntuple(i -> sum(a[i, j, j] for j in 1:D), D))) < 1e-12
  end
end

@testset "FlexoElectroMechanics: 3D with a viscous electro-mechanical model" begin
  # third-order contractions in 3D, and the internal variables passed after (F, E, Fbar, 𝔾); the viscous tangent
  # is not symmetric, so only the derivative of the residual is checked
  viscous = GeneralizedMaxwell(NeoHookean3D(λ=3.0, μ=1.0), ViscousPolyconvex(μ=2.0, τ=0.5))
  material = FlexoElectroModel(mechano=viscous, electro=IdealDielectric(ε=1.3), κ=2.5, μ=3.0, ℓ=0.4, ν=0.7)
  update_time_step!(material, 0.1)
  kine = (Kinematics(Mechano, Solid), Kinematics(Electro, Solid), Kinematics(Micromorphic, Solid))
  F, _, _ = get_Kinematics(kine[1])
  model = CartesianDiscreteModel((0, 1, 0, 1, 0, 1), (1, 1, 1))
  dΩ = Measure(Triangulation(model), 4)
  Vu = TestFESpace(model, ReferenceFE(lagrangian, VectorValue{3,Float64}, 2), conformity=:H1)
  Vφ = TestFESpace(model, ReferenceFE(lagrangian, Float64, 2), conformity=:H1)
  Vχ = TestFESpace(model, ReferenceFE(lagrangian, TensorValue{3,3,Float64,9}, 1), conformity=:H1)
  X = MultiFieldFESpace([Vu, Vφ, Vχ])
  un = FEFunction(Vu, 0.01 .* cos.(1:num_free_dofs(Vu)))
  vars = (F ∘ ∇(un)', CellState(material, dΩ)...)
  x = 0.05 .* sin.(1.3 .* (1:num_free_dofs(X)))
  dx = cos.(0.7 .* (1:num_free_dofs(X)))
  r(x) = assemble_vector(y -> residual(material, kine, FEFunction(X, x), y, dΩ, 1.0, vars...), X)
  K = assemble_matrix((dxh, y) -> jacobian(material, kine, FEFunction(X, x), dxh, y, dΩ, 1.0, vars...), X, X)
  h = 1e-6
  Kdx = (r(x + h * dx) - r(x - h * dx)) / (2h)
  @test norm(K * dx - Kdx) / norm(Kdx) < 1e-6
end
