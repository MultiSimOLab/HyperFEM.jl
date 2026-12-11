#*******************************************************************************
#    					 HarmonicModel
#*******************************************************************************

"""
    HarmonicModel(lf, bf, U, V, dirichlet; ls=LUSolver(), backend=:lazy)

Time-harmonic linear problem `bf(ω)(u, v) = lf(ω)(v)` on complex-valued spaces (`vector_type = Vector{ComplexF64}`),
with `ω` the load of the Dirichlet conditions. The first `solve!` builds the system and the symbolic setup of `ls`;
later frequencies re-assemble it in place and update the numerical setup. `backend`: `:lazy` (default), `:compiled`
(`using HyperFEMKernels`) or an [`AbstractBackend`](@ref). The model and its spaces hold the state of the last
frequency: one model, with its own spaces, per task or process. See [Harmonic problems](@ref).
"""
struct HarmonicModel{A,B,C,D,P,X,LS,BK<:AbstractBackend} <: ComputationalModel
    lf::A
    bf::B
    spaces::C
    dirichlet::D
    applicators::P
    x::X
    ls::LS
    backend::BK
    caches::Base.RefValue{Any}   # LinearSystemCache, built at the first frequency
end

function HarmonicModel(lf::Function, bf::Function, U, V, dirichlet; ls::LinearSolver=LUSolver(), backend=:lazy)
    _check_complex_space(U, "trial")
    _check_complex_space(V, "test")
    x = zero_free_values(U)
    applicators = (dirichlet_applicator(U, dirichlet),)
    HarmonicModel(lf, bf, (U, V), dirichlet, applicators, x, ls, as_backend(backend), Ref{Any}(nothing))
end

function _check_complex_space(space, name)
    T = eltype(get_vector_type(space))
    T <: Complex || error("HyperFEM: HarmonicModel needs complex-valued spaces, but the $name space has values of " *
                          "type $T; build the test space with vector_type = Vector{ComplexF64}")
    nothing
end

"""
    solve!(m::HarmonicModel, ω) -> x

Solution of the problem at the frequency `ω`: sets the Dirichlet values of the trial space at `ω`, assembles the
forms `lf(ω)`, `bf(ω)` and solves. Returns the free values of the model (`get_state(m)` is the FE function over
them), overwritten by the next solve: copy them to keep them.
"""
solve!(m::HarmonicModel, ω::Real) = solve!(m, Float64(ω))

function solve!(m::HarmonicModel, ω::Float64)
    U, V = m.spaces
    TrialFESpace!(U, m.applicators[1], ω)
    lf, bf = m.lf(ω), m.bf(ω)
    m.caches[] === nothing && (m.caches[] = _allocate_harmonic(m, lf, bf))
    _solve_harmonic!(m.caches[], lf, bf, U, V)
    return m.x
end

function _allocate_harmonic(m::HarmonicModel, lf, bf)
    U, V = m.spaces
    assem = assembler(m.backend, nothing, U, V)
    K, b, op = allocate_linear_system(m.backend, bf, lf, U, V, assem)
    _unassembled_cache(symbolic_setup(m.ls, K), K, b, m.x, assem, m.backend, op, true)
end

# function barrier: the cache is concrete here
function _solve_harmonic!(c::LinearSystemCache, lf, bf, U, V)
    c.op = linear_system!(c.backend, c.K, c.b, bf, lf, U, V, c.assem, c.op)
    c.stale = true
    c.assembled = true
    c.loaded = true
    Algebra.solve!(c.x, numerical_setup!(c), c.b)
    nothing
end

get_state(m::HarmonicModel) = FEFunction(get_trial_space(m), m.x)
get_spaces(m::HarmonicModel) = m.spaces
get_applicators(m::HarmonicModel) = m.applicators
get_backend(m::HarmonicModel) = m.backend
