# Weyl groups: elements are reduced words.

export WeylGroup, WeylGroupElem
export weyl_group, root_system, gens, gen, longest_element
export word, weyl_order
export weyl_orbit, dominant_weights
export degree, weyl_dimension
export is_singular
export right_descent_set, left_descent_set
export bruhat_leq, bruhat_descendants
export right_coset_reps, left_coset_reps

"""
    WeylGroup

The Weyl group of a root system of Dynkin type `DT` with rank `R`.

Semisimple.jl writes Weyl group actions on the right: `λ * x` denotes the usual action
of the Weyl group element `x` on the weight or root `λ`.

# Examples
```jldoctest
julia> using Semisimple

julia> weyl_order(TypeA(2))
6
```
"""
struct WeylGroup
  type::DynkinType
  refl::Matrix{UInt}
end
Base.:(==)(a::WeylGroup, b::WeylGroup) = a.type == b.type
Base.hash(a::WeylGroup, h::UInt) = hash(a.type, h)

"""
    weyl_group(DT::DynkinType) -> WeylGroup

Construct the Weyl group for the given Dynkin type.

# Examples
```jldoctest
julia> using Semisimple

julia> W = weyl_group(TypeA(2))
Weyl group of type A2
```
"""
weyl_group(dt::DynkinType) = WeylGroup(dt, _rootdata(dt).refl)
"""
    root_system(W::WeylGroup) -> RootSystem

Return the root system underlying the Weyl group `W`.

# Examples
```jldoctest
julia> using Semisimple

julia> root_system(weyl_group(TypeA(2)))
Root system of type A2, rank 2 with 3 positive roots
```
"""
root_system(W::WeylGroup) = RootSystem(W.type)
Base.show(io::IO, W::WeylGroup) = print(io, "Weyl group of type $(W.type)")

"""
    WeylGroupElem

An element of the Weyl group, stored as a reduced word (vector of simple
reflection indices).

# Examples
```jldoctest
julia> using Semisimple

julia> W = weyl_group(TypeA(2));

julia> W([1, 2])
s1 * s2
```
"""
struct WeylGroupElem
  parent::WeylGroup
  word::Vector{UInt8}
end
Base.parent(x::WeylGroupElem) = x.parent
"""
    word(x::WeylGroupElem) -> Vector{UInt8}

Return the reduced word of `x`.

# Examples
```jldoctest
julia> using Semisimple

julia> W = weyl_group(TypeA(2));

julia> word(W([1, 2]))
2-element Vector{UInt8}:
 0x01
 0x02
```
"""
word(x::WeylGroupElem) = x.word
"""
    Base.length(x::WeylGroupElem) -> Int

Return the length (number of simple reflections) of `x`.
"""
Base.length(x::WeylGroupElem) = length(x.word)
Base.:(==)(x::WeylGroupElem, y::WeylGroupElem) = x.parent == y.parent && x.word == y.word
Base.hash(x::WeylGroupElem, h::UInt) = hash(x.word, h)
Base.show(io::IO, x::WeylGroupElem) =
  print(io, isempty(x.word) ? "id" : join(("s$(i)" for i in x.word), " * "))

"""
    (W::WeylGroup)(word::Vector{<:Integer}; normalize=true) -> WeylGroupElem

Construct a Weyl group element from a word in simple reflections.
If `normalize=true`, reduces the word to short-lex normal form.

# Examples
```jldoctest
julia> using Semisimple

julia> W = weyl_group(TypeA(2));

julia> W([1, 1])
id
```
"""
function (W::WeylGroup)(word_in::Vector{<:Integer}; normalize::Bool=true)
  normalize || return WeylGroupElem(W, UInt8.(word_in))
  x = one(W)
  for s in word_in
    rmul!(x, UInt8(s))
  end
  return x
end
"""
    one(W::WeylGroup) -> WeylGroupElem

Return the identity element.

# Examples
```jldoctest
julia> using Semisimple

julia> one(weyl_group(TypeA(2)))
id
```
"""
Base.one(W::WeylGroup) = WeylGroupElem(W, UInt8[])
"""
    gen(W::WeylGroup, i) -> WeylGroupElem

Return the `i`-th simple reflection.

# Examples
```jldoctest
julia> using Semisimple

julia> gen(weyl_group(TypeA(2)), 1)
s1
```
"""
function gen(W::WeylGroup, i::Integer)
  1 <= i <= rank(W.type) ||
    throw(ArgumentError("Generator index $i out of range 1:$(rank(W.type))"))
  return WeylGroupElem(W, UInt8[i])
end
"""
    gens(W::WeylGroup) -> Vector{WeylGroupElem}

Return all simple reflections.

# Examples
```jldoctest
julia> using Semisimple

julia> gens(weyl_group(TypeA(2)))
2-element Vector{WeylGroupElem}:
 s1
 s2
```
"""
gens(W::WeylGroup) = [gen(W, i) for i in 1:rank(W.type)]

"""
    rmul!(x::WeylGroupElem, s::UInt8) -> WeylGroupElem

Multiply `x` from the right by the simple reflection `s`, maintaining
the reduced word in short-lex normal form.

Uses the reflection table from the root system.
"""
function rmul!(x::WeylGroupElem, s::UInt8)
  b, pos, letter = _explain_rmul(x, s, parent(x).refl)
  b ? insert!(x.word, pos, letter) : deleteat!(x.word, pos)
  return x
end

"""
Internal: determines what right-multiplication by `s` does to word `x`.

Returns `(insert::Bool, position::Int, letter::UInt8)`:
- if `insert=true`: insert `letter` at `position`
- if `insert=false`: delete the element at `position`
"""
function _explain_rmul(x::WeylGroupElem, s::UInt8, refl::Matrix{UInt})
  insert_index = length(x.word) + 1
  insert_letter = s
  root = UInt(s)
  for k in length(x.word):-1:1
    x.word[k] == root && return false, k, x.word[k]
    root = refl[Int(x.word[k]), Int(root)]
    iszero(root) &&
      error("Reduced-word insertion invariant violated in right multiplication")
    if root < x.word[k]
      insert_index = k
      insert_letter = UInt8(root)
    end
  end
  return true, insert_index, insert_letter
end

function Base.:*(x::WeylGroupElem, y::WeylGroupElem)
  parent(x) == parent(y) ||
    throw(ArgumentError("Cannot multiply elements from different Weyl groups"))
  result = WeylGroupElem(parent(x), copy(x.word))
  for s in y.word
    rmul!(result, s)
  end
  return result
end
function Base.inv(x::WeylGroupElem)
  y = one(parent(x))
  for s in Iterators.reverse(x.word)
    rmul!(y, s)
  end
  return y
end
Base.isone(x::WeylGroupElem) = isempty(x.word)
_rmul_simple(x::WeylGroupElem, s::Int) =
  rmul!(WeylGroupElem(parent(x), copy(x.word)), UInt8(s))
function Base.:^(x::WeylGroupElem, n::Integer)
  n < 0 && return inv(x)^(-n)
  result = one(parent(x))
  for _ in 1:n
    result = result * x
  end
  return result
end

"""
    *(r::RootSpaceElem, x::WeylGroupElem) -> RootSpaceElem

Right action of a Weyl group element on a root space element.
"""
function Base.:*(r::RootSpaceElem, x::WeylGroupElem)
  C = _same(r.type, x.parent.type).cartan
  R = length(r.vec)
  v = copy(r.vec)
  @inbounds for s in x.word
    pairing = 0
    for j in 1:R
      pairing += C[s, j] * v[j]
    end
    v[s] -= pairing
  end
  return _rse(r.type, v)
end

function _act(w::WeightLatticeElem, word::Vector{UInt8})
  C = w.type.cartan
  R = length(w.vec)
  v = copy(w.vec)
  @inbounds for s in word
    pairing = v[s]
    for j in 1:R
      v[j] -= pairing * C[j, s]
    end
  end
  return _wle(w.type, v)
end
"""
    *(w::WeightLatticeElem, x::WeylGroupElem) -> WeightLatticeElem

Right action of a Weyl group element on a weight.
"""
Base.:*(w::WeightLatticeElem, x::WeylGroupElem) =
  (_same(w.type, x.parent.type); _act(w, x.word))

function _longest_word(W::WeylGroup)
  dt = W.type
  cached = @atomic :acquire dt.w0
  cached === nothing || return cached
  R, C = rank(dt), dt.cartan
  w0 = one(W)
  wt = ones(Int, R)
  while (s = findfirst(>(0), wt)) !== nothing
    rmul!(w0, UInt8(s))
    pairing = wt[s]
    for j in 1:R
      wt[j] -= pairing * C[j, s]
    end
  end
  @atomic :release dt.w0 = w0.word
  return w0.word
end
"""
    longest_element(W::WeylGroup) -> WeylGroupElem

Compute the longest element w0 of the Weyl group.
Uses the iterative algorithm: repeatedly find a simple reflection that increases length.
The result is cached per Dynkin type.

# Examples
```jldoctest
julia> using Semisimple

julia> W = weyl_group(TypeA(2));

julia> w0 = longest_element(W);

julia> length(w0)
3
```
"""
longest_element(W::WeylGroup) = WeylGroupElem(W, _longest_word(W))

"""
    right_descent_set(w::WeylGroupElem) -> Vector{Int}

Return the right descent set of `w`, i.e. the indices `i` such that
`\\ell(ws_i) < \\ell(w)`.

# Examples
```jldoctest
julia> using Semisimple

julia> W = weyl_group(TypeA(2));

julia> right_descent_set(W([1, 2]))
1-element Vector{Int64}:
 2
```
"""
right_descent_set(w::WeylGroupElem) =
  [i for i in 1:rank(w.parent.type) if length(_rmul_simple(w, i)) < length(w)]
"""
    left_descent_set(w::WeylGroupElem) -> Vector{Int}

Return the left descent set of `w`, i.e. the indices `i` such that
`\\ell(s_iw) < \\ell(w)`.

# Examples
```jldoctest
julia> using Semisimple

julia> W = weyl_group(TypeA(2));

julia> left_descent_set(W([1, 2]))
1-element Vector{Int64}:
 1
```
"""
left_descent_set(w::WeylGroupElem) = right_descent_set(inv(w))

"""
    bruhat_leq(x::WeylGroupElem, y::WeylGroupElem) -> Bool

Return whether `x \\le y` in the (strong) Bruhat order.

# Examples
```jldoctest
julia> using Semisimple

julia> W = weyl_group(TypeA(2));

julia> bruhat_leq(gen(W, 1), W([1, 2]))
true
```
"""
function bruhat_leq(x::WeylGroupElem, y::WeylGroupElem)
  parent(x) == parent(y) ||
    throw(ArgumentError("Cannot compare elements from different Weyl groups"))
  length(x) > length(y) && return false
  x == y && return true
  isempty(y.word) && return false
  s = first(right_descent_set(y))
  ys = _rmul_simple(y, s)
  bruhat_leq(s in right_descent_set(x) ? _rmul_simple(x, s) : x, ys)
end
"""
    bruhat_descendants(w::WeylGroupElem) -> Vector{WeylGroupElem}

Return the immediate Bruhat descendants obtained by right-multiplying by
simple reflections in the right descent set.

# Examples
```jldoctest
julia> using Semisimple

julia> W = weyl_group(TypeA(2));

julia> bruhat_descendants(W([1, 2]))
1-element Vector{WeylGroupElem}:
 s1
```
"""
bruhat_descendants(w::WeylGroupElem) = [_rmul_simple(w, s) for s in right_descent_set(w)]

"""
    right_coset_reps(W::WeylGroup, I::AbstractVector{<:Integer}) -> Vector{WeylGroupElem}

Enumerate minimal right coset representatives for `W/W_I`, where `W_I` is the
parabolic subgroup generated by simple reflections in `I`.

Uses a weight-orbit BFS: the weight ``λ_I = \\sum_{j \\notin I} ω_j`` has stabilizer
exactly ``W_I``, so its ``W``-orbit has size ``|W/W_I|``.  Enumerates that orbit
using ``O(|W/W_I| \\cdot R)`` weight reflections, independent of ``|W|``.

# Examples
```jldoctest
julia> using Semisimple

julia> length(right_coset_reps(weyl_group(TypeA(2)), [1]))
3
```
"""
function right_coset_reps(W::WeylGroup, I::AbstractVector{<:Integer})
  R = rank(W.type)
  Iset = Set{Int}(Int.(I))
  for i in Iset
    1 <= i <= R || throw(ArgumentError("Parabolic index $i out of range 1:$R"))
  end
  λ = WeightLatticeElem(W.type, [j ∈ Iset ? 0 : 1 for j in 1:R])
  reps = [inv(u) for u in _coset_bfs(W, λ)]
  sort!(reps; by=w -> (length(w), w.word))
  return reps
end
function _coset_bfs(W::WeylGroup, λ::WeightLatticeElem)
  us = [one(W)]
  seen = Set([λ.vec])
  q = [us[1] => λ]
  while !isempty(q)
    u, μ = popfirst!(q)
    for j in 1:length(λ.vec)
      new_μ = reflect(μ, j)
      new_μ.vec in seen && continue
      push!(seen, new_μ.vec)
      new_u = _rmul_simple(u, j)
      push!(us, new_u)
      push!(q, new_u => new_μ)
    end
  end
  us
end
"""
    left_coset_reps(W::WeylGroup, I::AbstractVector{<:Integer}) -> Vector{WeylGroupElem}

Enumerate minimal left coset representatives for `W_I\\W`.

# Examples
```jldoctest
julia> using Semisimple

julia> length(left_coset_reps(weyl_group(TypeA(2)), [1]))
3
```
"""
left_coset_reps(W::WeylGroup, I::AbstractVector{<:Integer}) =
  [inv(w) for w in right_coset_reps(W, I)]

_order((c, N)::Factor) =
  if c == 'A'
    factorial(BigInt(N + 1))
  elseif c == 'B' || c == 'C'
    factorial(BigInt(N)) * BigInt(2)^N
  elseif c == 'D'
    factorial(BigInt(N)) * BigInt(2)^(N - 1)
  elseif c == 'E'
    BigInt((51840, 2903040, 696729600)[N - 5])
  else
    BigInt(c == 'F' ? 1152 : 12)
  end
"""
    weyl_order(DT::DynkinType) -> BigInt

Return the order of the Weyl group of type `DT`.

# Examples
```jldoctest
julia> using Semisimple

julia> weyl_order(TypeA(3))
24

julia> weyl_order(TypeE(8))
696729600
```
"""
weyl_order(dt::DynkinType) = prod(_order, dt.factors)

function weyl_orbit(w::WeightLatticeElem)
  orbit = WeightLatticeElem[]
  weylloop(w.type, w.vec) do tmp
    push!(orbit, _wle(w.type, copy(tmp)))
  end
  return orbit
end
"""
    weyl_orbit(DT::DynkinType, w::WeightLatticeElem) -> Vector{WeightLatticeElem}

Compute the full Weyl orbit of the weight `w`.

# Examples
```jldoctest
julia> using Semisimple

julia> length(weyl_orbit(TypeA(2), fundamental_weight(TypeA(2), 1)))
3
```
"""
weyl_orbit(dt::DynkinType, w::WeightLatticeElem) = (_same(dt, w.type); weyl_orbit(w))

function _dominant_weights_kernel(λ::Vector{Int}, dt::DynkinType, α_w::Vector{Vector{Int}})
  R = length(λ)
  result = Set([λ])
  todo = [λ]
  while !isempty(todo)
    new_todo = Vector{Int}[]
    for w in todo, α in α_w
      all(i -> (@inbounds w[i] >= α[i]), eachindex(w, α)) || continue
      w_sub = w - α
      if w_sub ∉ result
        push!(result, w_sub)
        push!(new_todo, w_sub)
      end
    end
    todo = new_todo
  end
  Cinv = dt.cartan_inv
  level_vec = [sum(Cinv[i, j] for i in 1:R) for j in 1:R]
  weights = collect(result)
  sort!(weights; by=w -> -sum(w[i] * level_vec[i] for i in 1:R))
  return weights
end

function dominant_weights(hw::WeightLatticeElem)
  is_dominant(hw) || throw(ArgumentError("Highest weight must be dominant"))
  data = _dominant_character_type_data(hw.type)
  return [_wle(hw.type, v) for v in _dominant_weights_kernel(hw.vec, hw.type, data.α_w)]
end
"""
    dominant_weights(DT::DynkinType, hw::WeightLatticeElem) -> Vector{WeightLatticeElem}

Compute the dominant weights occurring in the irreducible representation
with highest weight `hw`, sorted by decreasing level below `hw`.

The level of `μ` below `hw` is the root-lattice height of `hw - μ`,
i.e. the sum of coefficients when `hw - μ` is written in the simple root basis.

# Examples
```jldoctest
julia> using Semisimple

julia> λ = fundamental_weight(TypeA(2), 1) + fundamental_weight(TypeA(2), 2);

julia> length(dominant_weights(λ))
2
```
"""
dominant_weights(dt::DynkinType, hw::WeightLatticeElem) =
  (_same(dt, hw.type); dominant_weights(hw))

# ─── Weyl dimension formula ─────────────────────────────────────────────────

function _weyl_dimension_data(dt::DynkinType)
  cached = @atomic :acquire dt.weyldim
  cached === nothing || return cached
  d = dt.symmetrizer
  denom = BigInt(1)
  scaled = Vector{Int}[]
  for α in _rootdata(dt).positive_roots_list
    dα = d .* α
    push!(scaled, dα)
    Base.GMP.MPZ.mul_si!(denom, denom, sum(dα))
  end
  data = (denom, scaled)
  @atomic :release dt.weyldim = data
  return data
end

# ∏_{α>0} ⟨λ+ρ, α⟩ in place.
function _weyl_dim_numerator(λ::Vector{Int}, dα_all::Vector{Vector{Int}})
  numer = BigInt(1)
  R = length(λ)
  @inbounds for k in eachindex(dα_all)
    dα = dα_all[k]
    ip = 0
    for i in 1:R
      ip += (λ[i] + 1) * dα[i]
    end
    Base.GMP.MPZ.mul_si!(numer, numer, ip)
  end
  return numer
end

function degree(hw::WeightLatticeElem)
  is_dominant(hw) || throw(ArgumentError("Highest weight must be dominant"))
  denom, dα_all = _weyl_dimension_data(hw.type)
  numer = _weyl_dim_numerator(hw.vec, dα_all)
  result, rem = divrem(numer, denom)
  iszero(rem) || throw(
    DomainError(
      (numerator=numer, denominator=denom),
      "Weyl dimension formula for type $(hw.type) and highest weight $(hw.vec) gave the non-integer value $numer / $denom",
    ),
  )
  return result
end
"""
    degree(DT::DynkinType, hw::WeightLatticeElem) -> BigInt
    degree(hw::WeightLatticeElem) -> BigInt

Dimension of the irreducible representation with highest weight `hw`,
computed via the Weyl dimension formula:

``\\dim \\mathrm{V}(λ) = \\prod_{α > 0} \\frac{⟨λ + ρ, α^\\vee⟩}{⟨ρ, α^\\vee⟩}``

Equivalently, using the invariant bilinear form,
``\\prod_{α>0} (λ+ρ,α)/(ρ,α)``.

The denominator and the symmetrizer-scaled root vectors are precomputed once per
Dynkin type. The numerator is computed as
a `BigInt` product of `Int`-valued inner products via in-place GMP arithmetic.

# Examples
```jldoctest
julia> using Semisimple

julia> degree(fundamental_weight(TypeA(3), 1))
4

julia> degree(fundamental_weight(TypeB(3), 3))
8

julia> degree(fundamental_weight(TypeE(8), 8))
248

julia> [degree(fundamental_weight(TypeB(3), i)) for i in 1:3]
3-element Vector{BigInt}:
  7
 21
  8
```
"""
degree(dt::DynkinType, hw::WeightLatticeElem) = (_same(dt, hw.type); degree(hw))
"""
    degree(DT::DynkinType, v::AbstractVector{<:Integer}) -> BigInt

Dimension of the irreducible representation with highest weight given by
the integer vector `v` (in the fundamental weight basis).

This is a convenience wrapper: `degree(DT, v) == degree(WeightLatticeElem(DT, v))`.

# Examples
```jldoctest
julia> using Semisimple

julia> degree(TypeA(2), [1, 0])  # standard representation of A2
3

julia> degree(TypeE(8), [0, 0, 0, 0, 0, 0, 0, 1])  # adjoint of E8
248
```
"""
degree(dt::DynkinType, v::AbstractVector{<:Integer}) = degree(WeightLatticeElem(dt, v))
"""
    weyl_dimension(λ::WeightLatticeElem) -> BigInt
    weyl_dimension(DT::DynkinType, λ::WeightLatticeElem) -> BigInt
    weyl_dimension(DT::DynkinType, v::AbstractVector{<:Integer}) -> BigInt
    weyl_dimension(dt::DynkinType, v) -> BigInt

Synonym for [`degree`](@ref). Computes the dimension of the irreducible
representation via the Weyl dimension formula.
"""
weyl_dimension(λ::WeightLatticeElem) = degree(λ)
weyl_dimension(dt::DynkinType, v) = degree(dt, v)

"""
    is_singular(w::WeightLatticeElem, nodes=1:R) -> Bool

Check whether the weight `w` is singular, i.e. lies on some wall of a Weyl
chamber. Equivalently, `w` is singular iff `⟨α∨, w⟩ = 0` for some positive
root `α`.

For a dominant weight this simplifies to checking whether any fundamental
weight coordinate is zero. For a general weight, we first conjugate to the
dominant chamber.

Passing `nodes` restricts the question to the root subsystem spanned by
``S`` = `nodes`, as in [`conjugate_dominant_weight`](@ref): the result is then
whether ``⟨α^\\vee, w⟩ = 0`` for some positive root ``α`` of that subsystem.
This is the vanishing criterion of the relative
[`_borel_weil_bott`](@ref).

# Examples
```jldoctest
julia> using Semisimple

julia> is_singular(fundamental_weight(TypeA(2), 1))
true

julia> is_singular(weyl_vector(TypeA(2)))
false
```

For the subsystem spanned by the second node the only positive root is
``α_2``, so singularity is decided by the pairing with ``α_2^\\vee`` alone:

```jldoctest
julia> using Semisimple

julia> is_singular(fundamental_weight(TypeA(2), 1), (2,))
true

julia> is_singular(fundamental_weight(TypeA(2), 2), (2,))
false
```
"""
function is_singular(w::WeightLatticeElem, nodes=1:length(w.vec))
  dom = conjugate_dominant_weight(w, nodes)
  return any(s -> dom.vec[s] == 0, nodes)
end

"""
    _borel_weil_bott(λ::WeightLatticeElem, nodes=1:R) -> Union{Nothing, Tuple{Int, WeightLatticeElem}}

Apply the Borel–Weil–Bott theorem to the weight `λ`.

!!! note "Internal"
    The leading underscore marks this as internal: it is not exported, not part
    of the public API of `Semisimple.jl`, and not covered by semantic
    versioning. The theorem properly belongs to `PartialFlagVarieties.jl`, which
    builds it out of the exported
    [`conjugate_dominant_weight_with_length`](@ref); this implementation is kept
    here only to exercise the restricted fold from the tests.

Compute `μ = λ + ρ` and find the unique Weyl group element `w` such that
`w(μ)` is dominant. If `μ` is singular (lies on a Weyl chamber wall),
all cohomology vanishes and we return `nothing`. Otherwise, return
`(d, w(μ) - ρ)` where `d = ℓ(w)` is the cohomological degree, meaning

``\\mathrm{H}^d(G/B, \\mathcal{L}_λ) \\cong \\mathrm{V}_{w(μ)-ρ}^*``

and all other cohomology groups vanish.

Passing `nodes` restricts both the reflections and the singularity test to the
root subsystem spanned by ``S`` = `nodes`, so `w` is sought in
``\\mathrm{W}_S``.  This is the relative statement along a projection of flag
varieties, the higher direct images of ``\\mathcal{L}_λ`` along
``\\mathrm{G}/\\mathrm{B} \\to \\mathrm{G}/\\mathrm{P}_I`` with `nodes` the nodes
unmarked in ``I``: taking `nodes` to be all of them recovers the absolute
statement.  Note that ``ρ = ρ_{\\mathrm{G}}`` remains the right shift, because
``ρ_{\\mathrm{G}} - ρ_S`` pairs to zero with every coroot in ``S`` and is
therefore ``\\mathrm{W}_S``-invariant.

# Examples
```jldoctest
julia> using Semisimple; import Semisimple: _borel_weil_bott

julia> _borel_weil_bott(fundamental_weight(TypeA(2), 1))
(0, ω1)

julia> _borel_weil_bott(WeightLatticeElem(TypeA(2), [-2, 1]))
(1, 0)

julia> _borel_weil_bott(-weyl_vector(TypeA(2))) === nothing
true
```

The same weight, but reflecting only in the second node: it is already dominant
there, so it stays put in degree zero.

```jldoctest
julia> using Semisimple; import Semisimple: _borel_weil_bott

julia> _borel_weil_bott(WeightLatticeElem(TypeA(2), [-2, 1]), (2,))
(0, -2ω1 + ω2)

julia> _borel_weil_bott(-weyl_vector(TypeA(2)), (2,)) === nothing   # singular for s2 too
true
```
"""
function _borel_weil_bott(λ::WeightLatticeElem, nodes=1:length(λ.vec))
  ρ = weyl_vector(λ.type)
  μ_dom, d = conjugate_dominant_weight_with_length(λ + ρ, nodes)
  any(s -> μ_dom.vec[s] == 0, nodes) && return nothing
  return (d, μ_dom - ρ)
end
