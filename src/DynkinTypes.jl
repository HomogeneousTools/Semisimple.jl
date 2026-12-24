# Dynkin types as ordinary values: an interned object carrying its own data.

export DynkinType, ProductDynkinType
export TypeA, TypeB, TypeC, TypeD, TypeE, TypeF4, TypeG2
export rank, n_positive_roots, dimension
export n_components, component_type, component_ranks, component_offsets
export dynkin_diagram, DynkinDiagram
export parse_dynkin_type

import LinearAlgebra: rank

# Computed on first use and stored in the Dynkin type.
struct RootData
  positive_roots_list::Vector{Vector{Int}}
  positive_coroots_list::Vector{Vector{Int}}
  refl::Matrix{UInt}
  highest_coroot_idx::Int
end

struct DominantCharacterTypeData
  α_w::Vector{Vector{Int}}
  α_dot_α::Vector{Int}
  dα::Vector{Vector{Int}}
  max_level::Int
  roots_by_level::Vector{Vector{Int}}
end

const Factor = Tuple{Char,Int}

"""
    DynkinType
    DynkinType(factors::Vector{Tuple{Char,Int}})

A finite Dynkin type, simple or semisimple.

Dynkin types are values: they are created by [`TypeA`](@ref), …, [`TypeE`](@ref),
[`ProductDynkinType`](@ref) or [`parse_dynkin_type`](@ref), next to the constants
[`TypeF4`](@ref) and [`TypeG2`](@ref). They carry their Cartan data, and are interned:
the same type is the same object.
The vector constructor accepts pairs of family letters and ranks in factor order.

# Examples
```jldoctest
julia> using Semisimple

julia> DynkinType([('A', 2), ('G', 2)])
A2 × G2

julia> TypeA(2) isa DynkinType
true

julia> TypeA(2) === parse_dynkin_type("A2")
true
```
"""
mutable struct DynkinType
  const factors::Vector{Factor}
  const rank::Int
  const name::String
  const h::UInt
  const cartan::Matrix{Int}
  const symmetrizer::Vector{Int}
  const bilinear::Matrix{Int}
  const cartan_inv::Matrix{Rational{Int}}
  const omega_scale::Int
  const omega_form::Matrix{Int}
  const dual_permutation::Vector{Int}
  @atomic rootdata::Union{Nothing,RootData}
  @atomic rootset::Union{Nothing,Set{Vector{Int}}}
  @atomic weyldim::Union{Nothing,Tuple{BigInt,Vector{Vector{Int}}}}
  @atomic domdata::Union{Nothing,DominantCharacterTypeData}
  @atomic w0::Union{Nothing,Vector{UInt8}}
  @atomic cosets::Union{Nothing,Vector{Matrix{Int}}}

  function DynkinType(::Val{:raw}, factors::Vector{Factor})
    R = sum(last, factors)
    name = join(("$c$n" for (c, n) in factors), " × ")
    C, d = _cartan_data(factors, R)
    B = [d[i] * C[i, j] for i in 1:R, j in 1:R]
    Cinv = inv(Rational{Int}.(C))
    # With D the symmetrizer, C⁻ᵀ(DC)C⁻¹ = C⁻ᵀD.
    Bω = [Cinv[j, i] * d[j] for i in 1:R, j in 1:R]
    scale = Int(lcm(denominator.(Bω)))
    dual_permutation = Int[]
    for (c, N) in factors
      append!(dual_permutation, length(dual_permutation) .+ _dual_node.(c, N, 1:N))
    end
    new(factors, R, name, hash(name), C, d, B, Cinv, scale, Int.(Bω * scale),
      dual_permutation, nothing, nothing, nothing, nothing, nothing, nothing)
  end
end

# `-w₀` permutes the fundamental weights by a diagram automorphism, trivial
# except in types A, D (odd rank) and E₆.
_dual_node(c::Char, N::Int, i::Int) =
  if c == 'A'
    N + 1 - i
  elseif c == 'D' && isodd(N) && i >= N - 1
    2N - 1 - i
  elseif c == 'E' && N == 6
    (6, 2, 5, 4, 3, 1)[i]
  else
    i
  end

const _lock = ReentrantLock()
const _interned = Dict{Vector{Factor},DynkinType}()

function _check_factor(c::Char, n::Int)
  ok, need = if c == 'A'
    n >= 1, "N ≥ 1"
  elseif c == 'B' || c == 'C'
    n >= 2, "N ≥ 2"
  elseif c == 'D'
    n >= 3, "N ≥ 3"
  elseif c == 'E'
    n in (6, 7, 8), "N ∈ {6,7,8}"
  elseif c == 'F'
    n == 4, "N = 4"
  elseif c == 'G'
    n == 2, "N = 2"
  else
    throw(ArgumentError("unknown Dynkin family $c"))
  end
  ok || throw(ArgumentError("Type$c(N) requires $need, got N=$n"))
  nothing
end

function DynkinType(factors::Vector{Factor})
  isempty(factors) && throw(ArgumentError("need at least one Dynkin factor"))
  foreach(f -> _check_factor(f...), factors)
  lock(_lock)
  try
    dt = get(_interned, factors, nothing)
    dt === nothing || return dt
    return _interned[copy(factors)] = DynkinType(Val(:raw), copy(factors))
  finally
    unlock(_lock)
  end
end

# Identity is the fast path; objects deserialized from another package's
# precompile image are distinct copies, hence the structural fallback.
Base.:(==)(a::DynkinType, b::DynkinType) = a === b || (a.h == b.h && a.factors == b.factors)
Base.hash(a::DynkinType, h::UInt) = hash(a.h, h)
Base.broadcastable(dt::DynkinType) = Ref(dt)
Base.show(io::IO, dt::DynkinType) = print(io, dt.name)
# Shared data: never charge it to a cache entry that merely points at it.
(ss::Base.SummarySize)(::DynkinType) = 0

@inline _same(a::DynkinType, b::DynkinType) = a == b ? a : _mismatch(a, b)
@noinline _mismatch(a, b) = throw(ArgumentError("Dynkin types $a and $b differ"))

"""
    TypeA(N) -> DynkinType

Dynkin type ``\\mathrm{A}_N``: the root-system type of
``\\mathfrak{sl}_{N+1}(\\mathbb{C})`` and groups isogenous to
``\\mathrm{SL}_{N+1}``. Valid for ``N \\ge 1``.

# Examples
```jldoctest
julia> using Semisimple

julia> rank(TypeA(3))
3
```
"""
TypeA(n::Integer) = DynkinType(Factor[('A', Int(n))])
"""
    TypeB(N) -> DynkinType

Dynkin type ``\\mathrm{B}_N``: the root-system type of
``\\mathfrak{so}_{2N+1}(\\mathbb{C})`` and groups isogenous to
``\\mathrm{Spin}_{2N+1}`` or ``\\mathrm{SO}_{2N+1}``. Valid for ``N \\ge 2``.

# Examples
```jldoctest
julia> using Semisimple

julia> rank(TypeB(3))
3
```
"""
TypeB(n::Integer) = DynkinType(Factor[('B', Int(n))])
"""
    TypeC(N) -> DynkinType

Dynkin type ``\\mathrm{C}_N``: the root-system type of
``\\mathfrak{sp}_{2N}(\\mathbb{C})`` and groups isogenous to
``\\mathrm{Sp}_{2N}``. Valid for ``N \\ge 2``.

# Examples
```jldoctest
julia> using Semisimple

julia> rank(TypeC(3))
3
```
"""
TypeC(n::Integer) = DynkinType(Factor[('C', Int(n))])
"""
    TypeD(N) -> DynkinType

Dynkin type ``\\mathrm{D}_N``: the root-system type of
``\\mathfrak{so}_{2N}(\\mathbb{C})`` and groups isogenous to
``\\mathrm{Spin}_{2N}`` or ``\\mathrm{SO}_{2N}``. Valid for ``N \\ge 3``.

# Examples
```jldoctest
julia> using Semisimple

julia> rank(TypeD(4))
4
```
"""
TypeD(n::Integer) = DynkinType(Factor[('D', Int(n))])
"""
    TypeE(N) -> DynkinType

Exceptional Dynkin type ``\\mathrm{E}_N`` for ``N \\in \\{6,7,8\\}``.

# Examples
```jldoctest
julia> using Semisimple

julia> n_positive_roots(TypeE(6))
36
```
"""
TypeE(n::Integer) = DynkinType(Factor[('E', Int(n))])
"""
    ProductDynkinType(types::DynkinType...) -> DynkinType

Product of simple Dynkin types, representing a semisimple Lie algebra.
The factors of a product type among `types` are included separately.

# Examples
```jldoctest
julia> using Semisimple

julia> ProductDynkinType(TypeA(3), TypeD(5), TypeE(6))   # A3 × D5 × E6
A3 × D5 × E6
```
"""
ProductDynkinType(types::DynkinType...) =
  DynkinType(reduce(vcat, (t.factors for t in types)))

is_simple(dt::DynkinType) = n_components(dt) == 1
@inline isfam(dt::DynkinType, c::Char) = is_simple(dt) && first(only(dt.factors)) == c
simple_factors(dt::DynkinType) = [DynkinType(Factor[f]) for f in dt.factors]

"""
    parse_dynkin_type(s::AbstractString) -> DynkinType

Parse a Dynkin type written as usual, such as `"A3"` or `"A2xB3"`.

Factors are separated by `x` or `×`, and each factor is a letter (`A`–`G`) followed by a
rank. The ranks accepted are exactly those naming a type this package will work with, so
`"B1"` and `"D2"` are rejected rather than silently reinterpreted.

# Examples
```jldoctest
julia> using Semisimple

julia> parse_dynkin_type("A3")
A3

julia> parse_dynkin_type("A2xB3")
A2 × B3

julia> parse_dynkin_type("E6")
E6
```
"""
function parse_dynkin_type(s::AbstractString)
  stripped = strip(String(s))
  isempty(stripped) && throw(ArgumentError("empty Dynkin type string"))
  factors = Factor[]
  for part in split(stripped, r"[x×]")
    factor = strip(part)
    m = match(r"^([A-Ga-g])(\d+)$", factor)
    m === nothing && throw(
      ArgumentError(
        "cannot parse the Dynkin type factor \"$factor\", " *
        "expected something like \"A3\", \"B4\", \"E6\"",
      ),
    )
    push!(factors, (only(uppercase(m.captures[1])), parse(Int, m.captures[2])))
  end
  DynkinType(factors)
end

"""
    rank(DT::DynkinType) -> Int

Return the rank (dimension of the Cartan subalgebra) of the Dynkin type `DT`.

# Examples
```jldoctest
julia> using Semisimple

julia> rank(TypeA(3))
3

julia> rank(TypeE(8))
8
```
"""
rank(dt::DynkinType) = dt.rank

_npos((c, n)::Factor) =
  if c == 'A'
    n * (n + 1) ÷ 2
  elseif c == 'B' || c == 'C'
    n^2
  elseif c == 'D'
    n * (n - 1)
  elseif c == 'E'
    (36, 63, 120)[n - 5]
  elseif c == 'F'
    24
  else
    6
  end
"""
    n_positive_roots(DT::DynkinType) -> Int

Number of positive roots for a simple or product Dynkin type.

# Examples
```jldoctest
julia> using Semisimple

julia> n_positive_roots(TypeA(3))
6

julia> n_positive_roots(TypeE(8))
120
```
"""
n_positive_roots(dt::DynkinType) = sum(_npos, dt.factors)
"""
    dimension(DT::DynkinType) -> Int

Return the dimension of the semisimple Lie algebra of type `DT`.

For a semisimple Lie algebra of rank ``r`` with ``n`` positive roots,
the dimension is ``r + 2n`` (Cartan subalgebra plus positive and negative
root spaces).

Note: for the adjoint representation dimension (same number), use
[`degree`](@ref) on [`adjoint_representation`](@ref).

# Examples
```jldoctest
julia> using Semisimple

julia> dimension(TypeA(3))  # sl_4(C) has dimension 15
15

julia> dimension(TypeE(8))  # e_8(C) has dimension 248
248

julia> dimension(ProductDynkinType(TypeA(1), TypeA(1)))  # sl_2(C) ⊕ sl_2(C)
6
```
"""
dimension(dt::DynkinType) = rank(dt) + 2 * n_positive_roots(dt)

"""
    n_components(DT::DynkinType) -> Int

Number of simple factors in a product type.

# Examples
```jldoctest
julia> using Semisimple

julia> n_components(ProductDynkinType(TypeA(2), TypeB(2)))
2
```
"""
n_components(dt::DynkinType) = length(dt.factors)
"""
    component_type(DT::DynkinType, i::Integer) -> DynkinType

Return the `i`-th simple Dynkin type in a product.

# Examples
```jldoctest
julia> using Semisimple

julia> PT = ProductDynkinType(TypeA(2), TypeB(2));

julia> component_type(PT, 1)
A2

julia> component_type(PT, 2)
B2
```
"""
component_type(dt::DynkinType, i::Integer) = DynkinType(Factor[dt.factors[i]])
"""
    component_ranks(DT::DynkinType) -> Tuple

Return a tuple of ranks of the components.

# Examples
```jldoctest
julia> using Semisimple

julia> component_ranks(ProductDynkinType(TypeA(2), TypeB(3)))
(2, 3)
```
"""
component_ranks(dt::DynkinType) = Tuple(last.(dt.factors))
"""
    component_offsets(DT::DynkinType) -> Tuple

Return a tuple of starting index offsets for each component in the product type.
The i-th component occupies indices offset[i]+1 : offset[i]+rank(component_i).

# Examples
```jldoctest
julia> using Semisimple

julia> component_offsets(ProductDynkinType(TypeA(2), TypeB(3)))
(0, 2)
```
"""
component_offsets(dt::DynkinType) = Tuple(cumsum([0; last.(dt.factors)[1:(end - 1)]]))

# ─── Dynkin diagrams ─────────────────────────────────────────────────────────

"""
    DynkinDiagram

A pretty-printable wrapper around the text rendering of a Dynkin diagram.

Displaying a `DynkinDiagram` in the REPL renders the diagram automatically
without requiring `println`. Call `string` to recover the raw string.

See also: [`dynkin_diagram`](@ref).

# Examples
```jldoctest
julia> using Semisimple

julia> occursin(Char(10), string(dynkin_diagram(TypeA(2))))
true
```
"""
struct DynkinDiagram
  str::String
end
Base.show(io::IO, d::DynkinDiagram) = print(io, d.str)
Base.show(io::IO, ::MIME"text/plain", d::DynkinDiagram) = print(io, d.str)
Base.:(==)(a::DynkinDiagram, b::DynkinDiagram) = a.str == b.str
Base.:(==)(d::DynkinDiagram, s::AbstractString) = d.str == s
Base.:(==)(s::AbstractString, d::DynkinDiagram) = s == d.str
Base.string(d::DynkinDiagram) = d.str
Base.hash(d::DynkinDiagram, h::UInt) = hash(d.str, h)

# Nodes are drawn four columns apart.
_diagram_labels(nodes) = rstrip(join(rpad(i, 4) for i in nodes))

function _diagram((c, N)::Factor)
  c == 'F' && return "○───○═>═○───○\n1   2   3   4"
  c == 'G' && return "○≡<≡○\n1   2"
  if c == 'D'
    prefix = " "^(4 * (N - 2)) * "○ $N"
    fork = " "^(4 * (N - 2) - 1) * "/"
    return prefix * "\n" * fork * "\n" * join(fill("○", N - 1), "───") * "\n" *
           _diagram_labels(1:(N - 1))
  elseif c == 'E'
    main = join(fill("○", N - 1), "───")
    return " "^8 * "○ 2\n" * " "^8 * "|\n" * main * "\n" * _diagram_labels([1; 3:N])
  end
  nodes = if c == 'A'
    join(fill("○", N), "───")
  else
    arrow = c == 'B' ? "═>═○" : "═<═○"
    N == 2 ? "○" * arrow : join(fill("○", N - 1), "───") * arrow
  end
  nodes * "\n" * _diagram_labels(1:N)
end

"""
    dynkin_diagram(DT::DynkinType) -> DynkinDiagram

Return the Dynkin diagram for the given type as a [`DynkinDiagram`](@ref),
following Bourbaki conventions. The result pretty-prints automatically in
the REPL; call `string` to recover the raw multi-line string.

# Examples
```jldoctest
julia> using Semisimple

julia> dynkin_diagram(TypeA(4))
○───○───○───○
1   2   3   4

julia> dynkin_diagram(TypeB(3))
○───○═>═○
1   2   3

julia> dynkin_diagram(TypeG2)
○≡<≡○
1   2
```
"""
dynkin_diagram(dt::DynkinType) =
  if is_simple(dt)
    DynkinDiagram(_diagram(only(dt.factors)))
  else
    DynkinDiagram(join(("$(f[1])$(f[2]):\n" * _diagram(f) for f in dt.factors), "\n\n"))
  end
