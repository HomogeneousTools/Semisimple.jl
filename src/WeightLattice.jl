# Weights in the fundamental weight basis.

export WeightLatticeElem
export fundamental_weight, fundamental_weights, weyl_vector
export is_dominant, conjugate_dominant_weight, conjugate_dominant_weight_with_elem,
  conjugate_dominant_weight_with_length
export reflect
export coroot_pairing

"""
    WeightLatticeElem

An element of the weight lattice for Dynkin type `DT` of rank `R`,
stored as a `Vector{Int}` of coordinates in the fundamental weight basis
``(\\omega_1, \\ldots, \\omega_r)``.

The pairing with the i-th simple coroot is simply `w[i]`:
``\\langle \\alpha_i^\\vee, \\lambda \\rangle = \\lambda_i``

## Constructors

    WeightLatticeElem(DT::DynkinType, v::AbstractVector{<:Integer})
    WeightLatticeElem(DT::DynkinType, v::Tuple{Vararg{Integer}})
    WeightLatticeElem(DT::DynkinType)

The one-argument form is the zero weight, saving the caller from spelling out a vector of
`rank(DT)` zeros.

When an input vector has fewer entries than `rank(DT)`, the remaining coordinates are
silently filled with zeros. When `v` has more entries than `rank(DT)`, a
warning is emitted and only the first `rank(DT)` entries are used.

## Length handling

The `AbstractVector` constructor is meant as a convenience for interactive work.
For library code, tests, and reproducible computations, prefer the exact-length
tuple constructor so dimension mismatches are caught
immediately. Padding can change the intended weight by implicitly adding zero
coordinates, while truncation discards trailing coordinates after emitting a
warning.

# Examples
```jldoctest
julia> using Semisimple

julia> WeightLatticeElem(TypeA(3), [1, 2])   # padded with one zero
ω1 + 2ω2

julia> WeightLatticeElem(TypeA(3), [1, 2, 3])  # exact length
ω1 + 2ω2 + 3ω3

julia> using Test

julia> @test_logs (:warn, r"truncating to first 3 entries") WeightLatticeElem(TypeA(3), [1, 2, 3, 4])
ω1 + 2ω2 + 3ω3

julia> WeightLatticeElem(TypeA(3))   # the zero weight
0
```
"""
struct WeightLatticeElem
  type::DynkinType
  vec::Vector{Int}
  global _wle(dt::DynkinType, v::Vector{Int}) = new(dt, v)
end

function WeightLatticeElem(dt::DynkinType, v::AbstractVector{<:Integer})
  R = rank(dt)
  n = length(v)
  n > R &&
    @warn "weight vector has length $n but $dt has rank $R; truncating to first $R entries"
  _wle(dt, Int[i <= n ? v[i] : 0 for i in 1:R])
end
function WeightLatticeElem(dt::DynkinType, v::Tuple{Vararg{Integer}})
  length(v) == rank(dt) ||
    throw(ArgumentError("Vector length $(length(v)) does not match rank $(rank(dt))"))
  return _wle(dt, collect(Int, v))
end
WeightLatticeElem(dt::DynkinType) = _wle(dt, zeros(Int, rank(dt)))

coefficients(w::WeightLatticeElem) = copy(w.vec)
Base.getindex(w::WeightLatticeElem, i::Integer) = w.vec[i]
Base.:+(a::WeightLatticeElem, b::WeightLatticeElem) =
  _wle(_same(a.type, b.type), a.vec + b.vec)
Base.:-(a::WeightLatticeElem, b::WeightLatticeElem) =
  _wle(_same(a.type, b.type), a.vec - b.vec)
Base.:-(a::WeightLatticeElem) = _wle(a.type, -a.vec)
Base.:*(n::Integer, a::WeightLatticeElem) = _wle(a.type, n * a.vec)
Base.:*(a::WeightLatticeElem, n::Integer) = n * a
Base.:(==)(a::WeightLatticeElem, b::WeightLatticeElem) = a.type == b.type && a.vec == b.vec
Base.isequal(a::WeightLatticeElem, b::WeightLatticeElem) = a == b
Base.hash(a::WeightLatticeElem, h::UInt) = hash(a.vec, h)
Base.zero(a::WeightLatticeElem) = _wle(a.type, zero(a.vec))
Base.iszero(a::WeightLatticeElem) = iszero(a.vec)
Base.show(io::IO, w::WeightLatticeElem) = _show_combination(io, w.type, w.vec, "ω")

"""
    fundamental_weight(DT::DynkinType, i) -> WeightLatticeElem

Return the `i`-th fundamental weight ``\\omega_i``.

# Examples
```jldoctest
julia> using Semisimple

julia> fundamental_weight(TypeA(3), 1)
ω1

julia> fundamental_weight(TypeB(2), 2)
ω2
```
"""
function fundamental_weight(dt::DynkinType, i::Integer)
  R = rank(dt)
  1 <= i <= R || throw(ArgumentError("Fundamental weight index $i out of range 1:$R"))
  return _wle(dt, Int[j == i for j in 1:R])
end
"""
    fundamental_weights(DT::DynkinType) -> Vector{WeightLatticeElem}

Return all fundamental weights.

# Examples
```jldoctest
julia> using Semisimple

julia> fundamental_weights(TypeA(2))
2-element Vector{WeightLatticeElem}:
 ω1
 ω2
```
"""
fundamental_weights(dt::DynkinType) = [fundamental_weight(dt, i) for i in 1:rank(dt)]
"""
    weyl_vector(DT::DynkinType) -> WeightLatticeElem

Return the Weyl vector
``\\rho = \\omega_1 + \\omega_2 + \\cdots + \\omega_r = \\frac{1}{2}\\sum_{\\alpha > 0} \\alpha``.

# Examples
```jldoctest
julia> using Semisimple

julia> weyl_vector(TypeA(3))
ω1 + ω2 + ω3
```
"""
weyl_vector(dt::DynkinType) = _wle(dt, ones(Int, rank(dt)))

"""
    is_dominant(w::WeightLatticeElem) -> Bool

A weight is dominant iff all its coordinates (pairings with simple coroots) are `>= 0`.

# Examples
```jldoctest
julia> using Semisimple

julia> is_dominant(fundamental_weight(TypeA(2), 1))
true

julia> is_dominant(WeightLatticeElem(TypeA(2), [-1, 1]))
false
```
"""
is_dominant(w::WeightLatticeElem) = all(>=(0), w.vec)

"""
    WeightLatticeElem(r::RootSpaceElem) -> WeightLatticeElem

Convert a root space element to weight coordinates.
Since ``\\alpha_i = \\sum_j C_{ji} \\omega_j``, the weight coordinates of
``v = \\sum_i v_i \\alpha_i`` are
``w_j = \\sum_i C_{ji} v_i = (Cv)_j``.

# Examples
```jldoctest
julia> using Semisimple

julia> WeightLatticeElem(RootSpaceElem(TypeA(2), [1, 0]))
2ω1 - ω2
```
"""
WeightLatticeElem(r::RootSpaceElem) = _wle(r.type, r.type.cartan * r.vec)

"""
    RootSpaceElem(w::WeightLatticeElem) -> RootSpaceElem

Convert a weight to root coordinates.

Throws an `ArgumentError` when the weight does not lie in the root lattice,
since the inverse Cartan-matrix coordinates are then non-integral.

``v = C^{-1} w``

# Examples
```jldoctest
julia> using Semisimple

julia> RootSpaceElem(WeightLatticeElem(TypeA(2), [2, -1]))
α1

julia> RootSpaceElem(fundamental_weight(TypeA(2), 1))
ERROR: ArgumentError: Weight does not lie in the root lattice
[...]
```
"""
function RootSpaceElem(w::WeightLatticeElem)
  v = w.type.cartan_inv * w.vec
  all(isinteger, v) || throw(ArgumentError("Weight does not lie in the root lattice"))
  _rse(w.type, Int.(v))
end

"""
    reflect(w::WeightLatticeElem, s::Integer) -> WeightLatticeElem

Reflect `w` by the `s`-th simple reflection:
``s_s(\\lambda) = \\lambda - \\langle \\alpha_s^\\vee, \\lambda \\rangle \\alpha_s``

In the fundamental weight basis,
``\\langle \\alpha_s^\\vee, \\lambda \\rangle = \\lambda_s`` and
``\\alpha_s = \\sum_j C_{js} \\omega_j``,
so the new weight has coordinates:
``(s_s(\\lambda))_j = \\lambda_j - \\lambda_s C_{js}``

# Examples
```jldoctest
julia> using Semisimple

julia> reflect(WeightLatticeElem(TypeA(2), [2, 1]), 1)
-2ω1 + 3ω2
```
"""
function reflect(w::WeightLatticeElem, s::Integer)
  C = w.type.cartan
  pairing = w.vec[s]
  v = w.vec
  _wle(w.type, [v[j] - pairing * C[j, s] for j in eachindex(v)])
end

"""
    reflect(w::WeightLatticeElem, β::RootSpaceElem) -> WeightLatticeElem

Reflect `w` by the root `β`:
``s_\\beta(\\lambda) = \\lambda - \\langle \\beta^\\vee, \\lambda \\rangle \\beta``
where ``\\langle \\beta^\\vee, \\lambda \\rangle = 2(\\beta, \\lambda) / (\\beta, \\beta)``.

The argument ``\\beta`` must be an actual root of the root system.

# Examples
```jldoctest
julia> using Semisimple

julia> reflect(fundamental_weight(TypeA(2), 1), simple_root(RootSystem(TypeA(2)), 1))
-ω1 + ω2
```
"""
function reflect(w::WeightLatticeElem, β::RootSpaceElem)
  dt = _same(w.type, β.type)
  is_root(β) || throw(ArgumentError("β must be a root"))
  d = dt.symmetrizer
  Cβ = dt.cartan * β.vec
  numer = denom = 0
  @inbounds for i in eachindex(d)
    numer += d[i] * β.vec[i] * w.vec[i]
    denom += d[i] * β.vec[i] * Cβ[i]
  end
  _wle(dt, w.vec - div(2 * numer, denom) * Cβ)
end

function _check_nodes(nodes, R::Integer)
  for s in nodes
    1 <= s <= R || throw(ArgumentError("Reflection node $s is out of range for rank $R"))
  end
  return nodes
end

@inline function _fold_dominant!(v, C::Matrix{Int}, R::Int, nodes=1:R)
  _check_nodes(nodes, R)
  len = 0
  s = 1
  @inbounds while s <= R
    if v[s] < 0 && s in nodes
      pairing = v[s]
      for j in 1:R
        v[j] -= pairing * C[j, s]
      end
      len += 1
      s = 1
    else
      s += 1
    end
  end
  return len
end

"""
    conjugate_dominant_weight_with_length(w::WeightLatticeElem, nodes=1:R) -> (WeightLatticeElem, Int)

Return the dominant weight in the Weyl orbit of `w` together with the number
of simple reflections applied (i.e. the length of the Weyl group element
mapping `w` into the dominant chamber).

This is faster than [`conjugate_dominant_weight_with_elem`](@ref) because it
only tracks a counter instead of building the full word.

Passing `nodes` reflects only in those simple roots, as in
[`conjugate_dominant_weight`](@ref); the length is then that of an element of
``\\mathrm{W}_S``.

# Examples
```jldoctest
julia> using Semisimple

julia> conjugate_dominant_weight_with_length(WeightLatticeElem(TypeA(2), [-1, 1]))
(ω1, 1)

julia> conjugate_dominant_weight_with_length(fundamental_weight(TypeA(3), 1))
(ω1, 0)

julia> conjugate_dominant_weight_with_length(WeightLatticeElem(TypeA(3), [-1, 2, -1]), (2, 3))
(-ω1 + ω2 + ω3, 1)
```
"""
@inline function conjugate_dominant_weight_with_length(
  w::WeightLatticeElem, nodes=1:length(w.vec)
)
  R = length(w.vec)
  v = copy(w.vec)
  len = _fold_dominant!(v, w.type.cartan, R, nodes)
  return _wle(w.type, v), len
end
"""
    conjugate_dominant_weight(w::WeightLatticeElem, nodes=1:R) -> WeightLatticeElem

Return the unique dominant weight in the Weyl orbit of `w`.

Passing `nodes` reflects only in those simple roots, giving the unique
``\\mathrm{W}_S``-orbit representative that is dominant for the root subsystem
spanned by ``S`` = `nodes`, i.e. dominant for the corresponding Levi subgroup.
The coordinates outside `nodes` are still moved along.

`nodes` may be any iterable of node indices — a tuple, vector, range or `Set` —
and defaults to every simple root.  A node outside `1:R` throws an
`ArgumentError`.

# Examples
```jldoctest
julia> using Semisimple

julia> conjugate_dominant_weight(WeightLatticeElem(TypeA(2), [-1, 1]))
ω1

julia> conjugate_dominant_weight(fundamental_weight(TypeA(3), 1))
ω1
```

Reflecting only in the second node leaves the first coordinate negative, since
``s_2`` is the only reflection available:

```jldoctest
julia> using Semisimple

julia> conjugate_dominant_weight(WeightLatticeElem(TypeA(2), [-1, -1]), (2,))
-2ω1 + ω2
```
"""
@inline conjugate_dominant_weight(w::WeightLatticeElem, nodes=1:length(w.vec)) =
  first(conjugate_dominant_weight_with_length(w, nodes))

"""
    conjugate_dominant_weight_with_elem(w::WeightLatticeElem, nodes=1:R) -> (WeightLatticeElem, Vector{Int})

Return the dominant weight and the sequence of simple reflections applied.

Passing `nodes` reflects only in those simple roots, as in
[`conjugate_dominant_weight`](@ref); the word is then a reduced word of an
element of ``\\mathrm{W}_S``.

# Examples
```jldoctest
julia> using Semisimple

julia> conjugate_dominant_weight_with_elem(WeightLatticeElem(TypeA(2), [-1, 1]))
(ω1, [1])

julia> conjugate_dominant_weight_with_elem(WeightLatticeElem(TypeA(2), [-1, 1]), (2,))
(-ω1 + ω2, Int64[])
```
"""
function conjugate_dominant_weight_with_elem(w::WeightLatticeElem, nodes=1:length(w.vec))
  R = length(w.vec)
  C = w.type.cartan
  _check_nodes(nodes, R)
  v = copy(w.vec)
  word = Int[]
  s = 1
  while s <= R
    if v[s] < 0 && s in nodes
      pairing = v[s]
      for j in 1:R
        v[j] -= pairing * C[j, s]
      end
      push!(word, s)
      s = 1
    else
      s += 1
    end
  end
  return _wle(w.type, v), word
end

"""
    coroot_pairing(λ::WeightLatticeElem, c::RootSpaceElem) -> Int
    coroot_pairing(β::RootSpaceElem, c::RootSpaceElem) -> Int

Compute the natural pairing ``\\langle c, \\lambda \\rangle`` of a weight ``\\lambda``,
or of a root ``\\beta`` viewed as a weight, with a coroot ``c``.

The coroot is given in the basis of simple coroots, as returned by
[`simple_coroots`](@ref), [`positive_coroots`](@ref) and [`highest_coroot`](@ref).
As ``\\langle \\alpha_i^\\vee, \\omega_j \\rangle = \\delta_{ij}``, the pairing is
``\\sum_i c_i \\lambda_i``.

# Examples
```jldoctest
julia> using Semisimple

julia> c = highest_coroot(RootSystem(TypeB(2)))
2α1 + α2

julia> coroot_pairing(weyl_vector(TypeB(2)), c)
3

julia> coroot_pairing(simple_root(RootSystem(TypeB(2)), 1), c)
2
```
"""
coroot_pairing(λ::WeightLatticeElem, c::RootSpaceElem) =
  (_same(λ.type, c.type); dot(λ.vec, c.vec))
coroot_pairing(β::RootSpaceElem, c::RootSpaceElem) =
  coroot_pairing(WeightLatticeElem(β), c)

"""
    dot(r::RootSpaceElem, w::WeightLatticeElem) -> Rational{Int}

Compute the inner product ``(\\alpha, \\lambda)`` between a root ``\\alpha``
(in simple-root coordinates) and a weight ``\\lambda`` (in fundamental-weight coordinates).

Following OSCAR's convention:
``(\\alpha, \\lambda) = \\sum_i \\alpha_i d_i \\lambda_i``
where `d` is the Cartan symmetrizer.

This works because
``(\\alpha_i, \\omega_j) = d_i \\delta_{ij}``,
which follows from
``\\langle \\alpha_i^\\vee, \\omega_j \\rangle = \\delta_{ij}``
and
``\\alpha_i^\\vee = \\alpha_i / d_i``
in the bilinear-form sense.

# Examples
```jldoctest
julia> using Semisimple

julia> dot(simple_root(RootSystem(TypeA(2)), 1), fundamental_weight(TypeA(2), 1))
1//1
```
"""
function dot(r::RootSpaceElem, w::WeightLatticeElem)
  d = _same(r.type, w.type).symmetrizer
  Rational{Int}(sum(r.vec[i] * d[i] * w.vec[i] for i in 1:length(w.vec)))
end
dot(w::WeightLatticeElem, r::RootSpaceElem) = dot(r, w)

"""
    dot(w1::WeightLatticeElem, w2::WeightLatticeElem) -> Rational{Int}

Compute the inner product ``(\\lambda, \\mu)`` between two weights.
Both weights are given in fundamental-weight coordinates. The computation uses
the stored scaled bilinear form in this basis.

# Examples
```jldoctest
julia> using Semisimple

julia> dot(fundamental_weight(TypeA(2), 1), fundamental_weight(TypeA(2), 1))
2//3
```
"""
function dot(w1::WeightLatticeElem, w2::WeightLatticeElem)
  dt = _same(w1.type, w2.type)
  B = dt.omega_form
  s = 0
  @inbounds for j in 1:length(w2.vec), i in 1:length(w1.vec)
    # Checked, as rational arithmetic without the scaling would be
    s = Base.checked_add(
      s, Base.checked_mul(Base.checked_mul(w1.vec[i], B[i, j]), w2.vec[j])
    )
  end
  s // dt.omega_scale
end
