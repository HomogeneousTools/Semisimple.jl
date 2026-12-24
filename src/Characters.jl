# Weyl characters.

export WeylCharacter
export dominant_character, freudenthal_formula, weight_multiplicity
export tensor_product, dual
export adams_operator, symmetric_power, exterior_power
export Sym, ⋀
export plethysm
export is_effective, is_irreducible, highest_weight
export character_from_weights
export add!, addmul!
export dynkin_index, casimir_eigenvalue, congruency_class
export frobenius_schur_indicator, is_self_dual
export adjoint_representation
export lr_tensor_product

"""
    WeylCharacter

An element of the representation ring (Grothendieck ring) of a semisimple
Lie algebra of Dynkin type `DT` with rank `R`.

Computationally, this is stored as a `Dict{WeightLatticeElem, Int}`
mapping dominant highest weights to irreducible multiplicities. Positive
multiplicities correspond to actual representations; negative multiplicities
arise in virtual differences.

This is distinct from the full weight-multiplicity character returned by
[`freudenthal_formula`](@ref) and the dominant-representative weight
multiplicity dictionary returned by [`dominant_character`](@ref).

# Examples
```jldoctest
julia> using Semisimple

julia> ω1 = fundamental_weight(TypeA(2), 1);

julia> V = WeylCharacter(ω1)
A2(1, 0)

julia> V + V == 2 * V
true
```
"""
struct WeylCharacter
  type::DynkinType
  terms::Dict{WeightLatticeElem,Int}
  global _wch(dt::DynkinType, terms::Dict{WeightLatticeElem,Int}) = new(dt, terms)
end

_unit_char(dt::DynkinType) = WeylCharacter(WeightLatticeElem(dt))

"""
    WeylCharacter(λ::WeightLatticeElem, m::Integer=1)

Irreducible character ``m \\cdot \\mathrm{V}(λ)``. Requires `λ` to be dominant.
"""
function WeylCharacter(λ::WeightLatticeElem, m::Integer=1)
  is_dominant(λ) || throw(ArgumentError("Weight must be dominant"))
  d = Dict{WeightLatticeElem,Int}()
  iszero(m) || (d[λ] = Int(m))
  return _wch(λ.type, d)
end
"""
    WeylCharacter(DT::DynkinType, v) -> WeylCharacter

Irreducible character ``\\mathrm{V}(λ)`` where `λ` is the dominant weight
with the given coordinates in the fundamental weight basis.

# Examples
```jldoctest
julia> using Semisimple

julia> WeylCharacter(TypeA(2), [1, 0])
A2(1, 0)
```
"""
WeylCharacter(dt::DynkinType, v::AbstractVector{<:Integer}) =
  WeylCharacter(WeightLatticeElem(dt, v))
"""
    WeylCharacter(DT::DynkinType) -> WeylCharacter

The zero virtual character (additive identity).
"""
WeylCharacter(dt::DynkinType) = _wch(dt, Dict{WeightLatticeElem,Int}())

# Cache accounting without walking the dictionary: the weights share one type
# object, so only the slots (and heap-allocated coordinates) are charged.
(ss::Base.SummarySize)(V::WeylCharacter) =
  sizeof(V.terms.slots) + sizeof(V.terms.keys) + sizeof(V.terms.vals) +
  length(V.terms) * (40 + 8 * V.type.rank)

Base.copy(V::WeylCharacter) = _wch(V.type, copy(V.terms))

Base.iszero(V::WeylCharacter) = isempty(V.terms)
Base.isone(V::WeylCharacter) =
  length(V.terms) == 1 && iszero(first(keys(V.terms))) && first(values(V.terms)) == 1
"""
    is_effective(V::WeylCharacter) -> Bool

True when all multiplicities are non-negative, i.e. `V` corresponds to
an actual (not merely virtual) representation.

# Examples
```jldoctest
julia> using Semisimple

julia> V = WeylCharacter(fundamental_weight(TypeA(2), 1));

julia> is_effective(V - 2V)
false

julia> is_effective(V - V)
true
```
"""
is_effective(V::WeylCharacter) = all(>=(0), values(V.terms))
"""
    is_irreducible(V::WeylCharacter) -> Bool

True when `V` is a single irreducible with multiplicity 1.

# Examples
```jldoctest
julia> using Semisimple

julia> V = WeylCharacter(fundamental_weight(TypeA(2), 1));

julia> is_irreducible(V)
true

julia> is_irreducible(2V)
false
```
"""
is_irreducible(V::WeylCharacter) = length(V.terms) == 1 && first(values(V.terms)) == 1
"""
    highest_weight(V::WeylCharacter) -> WeightLatticeElem

Return the highest weight of an irreducible virtual character.
Throws if `V` is not irreducible.

# Examples
```jldoctest
julia> using Semisimple

julia> V = WeylCharacter(fundamental_weight(TypeA(2), 1));

julia> highest_weight(V)
ω1
```
"""
function highest_weight(V::WeylCharacter)
  is_irreducible(V) || error("Character is not irreducible")
  return first(keys(V.terms))
end
"""
    degree(V::WeylCharacter) -> BigInt

Return the (signed) dimension of a character in the representation ring.

For a virtual character `V = ∑ mᵢ V(λᵢ)` (with `mᵢ` possibly negative), returns:
```
deg(V) = ∑ mᵢ dim(V(λᵢ))
```

For effective characters (all `mᵢ ≥ 0`) this equals the total dimension of the
corresponding representation. For virtual characters (some `mᵢ < 0`) the result
can be negative or zero; this is the Euler characteristic in the representation ring.

Returns a `BigInt`.

# Examples
```jldoctest
julia> using Semisimple

julia> ω1 = fundamental_weight(TypeA(2), 1);

julia> V = WeylCharacter(ω1);

julia> degree(V)  # dim of standard representation
3

julia> degree(V^2)  # dim of V ⊗ V = Sym²V ⊕ ⋀²V
9

julia> degree(Sym(2, V))  # dim of Sym²V
6

julia> # Virtual character: V(ω1) - V(ω2) has degree 0 (both dim 3)
       degree(V - WeylCharacter(fundamental_weight(TypeA(2), 2)))
0

julia> ω8 = fundamental_weight(TypeE(8), 8);

julia> degree(WeylCharacter(ω8))
248
```
"""
function degree(V::WeylCharacter)
  result = BigInt(0)
  for (λ, m) in V.terms
    result += m * degree(λ)
  end
  return result
end

Base.iterate(V::WeylCharacter, args...) = iterate(V.terms, args...)
Base.length(V::WeylCharacter) = length(V.terms)
Base.eltype(::Type{WeylCharacter}) = Pair{WeightLatticeElem,Int}
Base.pairs(V::WeylCharacter) = pairs(V.terms)
Base.keys(V::WeylCharacter) = keys(V.terms)
Base.values(V::WeylCharacter) = values(V.terms)

function Base.show(io::IO, V::WeylCharacter)
  isempty(V.terms) && return print(io, "0")
  first_term = true
  for (w, m) in sort!(collect(V.terms); by=p -> p.first.vec, rev=true)
    print(io, first_term ? (m < 0 ? "-" : "") : (m < 0 ? " - " : " + "))
    abs(m) == 1 || print(io, abs(m), "*")
    print(io, V.type.name, "(", join(w.vec, ", "), ")")
    first_term = false
  end
end

"""
    addmul!(V::WeylCharacter, W::WeylCharacter, c::Integer) -> WeylCharacter

Add `c * W` into `V` in-place, modifying `V`. Returns `V`.

Coefficients are `Int`s; an `OverflowError` is thrown if one does not fit.

# Examples
```jldoctest
julia> using Semisimple

julia> ω1 = fundamental_weight(TypeA(2), 1);

julia> V = WeylCharacter(TypeA(2)); W = WeylCharacter(ω1);

julia> addmul!(V, W, 3) == 3 * WeylCharacter(ω1)
true
```
"""
function addmul!(V::WeylCharacter, W::WeylCharacter, c::Integer)
  _same(V.type, W.type)
  iszero(c) && return V
  for (λ, m) in W.terms
    new_m = Base.checked_add(get(V.terms, λ, 0), Base.checked_mul(Int(c), m))
    if iszero(new_m)
      delete!(V.terms, λ)
    else
      V.terms[λ] = new_m
    end
  end
  return V
end
"""
    add!(V::WeylCharacter, W::WeylCharacter) -> WeylCharacter

Add `W` into `V` in-place, modifying `V`. Returns `V`.

# Examples
```jldoctest
julia> using Semisimple

julia> ω1 = fundamental_weight(TypeA(2), 1);

julia> V = WeylCharacter(ω1); W = WeylCharacter(ω1);

julia> add!(V, W) == 2 * WeylCharacter(ω1)
true
```
"""
add!(V::WeylCharacter, W::WeylCharacter) = addmul!(V, W, 1)

Base.:+(V::WeylCharacter, W::WeylCharacter) = addmul!(_wch(V.type, copy(V.terms)), W, 1)
Base.:-(V::WeylCharacter, W::WeylCharacter) = addmul!(_wch(V.type, copy(V.terms)), W, -1)
Base.:-(V::WeylCharacter) = (-1) * V
function Base.:*(a::Integer, V::WeylCharacter)
  result = WeylCharacter(V.type)
  iszero(a) && return result
  for (λ, m) in V.terms
    result.terms[λ] = Base.checked_mul(Int(a), m)
  end
  return result
end
Base.:*(V::WeylCharacter, a::Integer) = a * V
"""
    *(V::WeylCharacter, W::WeylCharacter) -> WeylCharacter

Tensor product of virtual characters, computed via Brauer–Klimyk.
Equivalent to the ring multiplication in the representation ring.
"""
Base.:*(V::WeylCharacter, W::WeylCharacter) = tensor_product(V, W)
"""
    ^(V::WeylCharacter, n::Integer) -> WeylCharacter

Compute the `n`-th tensor power of `V`.

**Algorithm choice:** uses right-to-left sequential multiplication
`V ⊗ (V ⊗ (V ⊗ ⋯))` rather than repeated squaring.

With Brauer–Klimyk, the cost of `A ⊗ B` is proportional to
`|A| × Weyl-orbit-size(B)` (or vice versa). Sequential multiplication
keeps one factor always equal to the original small `V`, so every step is
`O(|V| × orbit_size(V^{r−1}))`. Repeated squaring would let both factors
grow: the intermediate result `V^{n/2}` can be much larger than `V` itself,
making each squaring step significantly more expensive.

# Examples
```jldoctest
julia> using Semisimple

julia> ω1 = fundamental_weight(TypeA(2), 1);

julia> V = WeylCharacter(ω1);

julia> V^2 == tensor_product(ω1, ω1)
true

julia> V^0 == WeylCharacter(zero(ω1))
true
```
"""
function Base.:^(V::WeylCharacter, n::Integer)
  n < 0 && throw(ArgumentError("WeylCharacter power requires n ≥ 0"))
  n == 0 && return _unit_char(V.type)
  n == 1 && return copy(V)
  result = V
  for _ in 2:n
    result = V * result
  end
  return result
end
Base.:(==)(V::WeylCharacter, W::WeylCharacter) = V.type == W.type && V.terms == W.terms
Base.hash(V::WeylCharacter, h::UInt) = hash(V.terms, h)

"""
    tensor_product(V::WeylCharacter, W::WeylCharacter) -> WeylCharacter

Tensor product decomposition of two virtual characters.
Iterates over all pairs `(λ, m)` in `V` and `(μ, n)` in `W`, computes
`tensor_product(λ, μ)` via Brauer–Klimyk, and accumulates `m * n * result`.

# Examples
```jldoctest
julia> using Semisimple

julia> ω1 = fundamental_weight(TypeA(2), 1);

julia> V = WeylCharacter(ω1);

julia> V * V == Sym(2, V) + ⋀(2, V)
true

julia> V^3  # right-to-left tensor power
A2(3, 0) + 2*A2(1, 1) + A2(0, 0)
```
"""
function tensor_product(V::WeylCharacter, W::WeylCharacter)
  _same(V.type, W.type)
  length(V.terms) > length(W.terms) && ((V, W) = (W, V))
  result = WeylCharacter(V.type)
  for (λ, m) in V.terms, (μ, n) in W.terms
    addmul!(result, tensor_product(λ, μ), Base.checked_mul(m, n))
  end
  return result
end

# ─── Freudenthal ─────────────────────────────────────────────────────────────

"""
    freudenthal_formula(λ::WeightLatticeElem) -> Dict{Vector{Int}, BigInt}

Compute the full weight multiplicity dictionary of the irreducible representation
``\\mathrm{V}(λ)``.

Returns a dictionary mapping *every* weight (in fundamental weight coordinates) to
its multiplicity. Only weights with non-zero multiplicity are included.

Multiplicities are returned as `BigInt` because they can exceed `typemax(Int64)`
for large representations (e.g. ``\\mathrm{V}(ρ)`` of E₈).

Internally, this calls [`dominant_character`](@ref) to compute multiplicities of
dominant weights via Freudenthal's recursion, then expands each dominant weight
to its full Weyl orbit.

# Examples
```jldoctest
julia> using Semisimple

julia> ω1 = fundamental_weight(TypeA(2), 1);

julia> mults = freudenthal_formula(ω1);

julia> mults[[1, 0]]
1

julia> sum(values(mults))  # = dim V(ω1) = 3
3

julia> ω2 = fundamental_weight(TypeA(2), 2);

julia> mults = freudenthal_formula(ω1 + ω2);  # adjoint of A2

julia> length(mults)  # 7 distinct weights
7

julia> sum(values(mults))  # dim = 8
8
```
"""
freudenthal_formula(λ::WeightLatticeElem) =
  _expand_dominant_orbits(λ.type, _dominant_character(λ), 1)

"""
    _expand_dominant_orbits(DT::DynkinType, dom_mults, k) -> Dict{Vector{Int}, BigInt}

Expand a dominant-only multiplicity dictionary to the full weight system,
scaling every weight by `k` (`k = 1` for the plain character, `k > 1` for the
`k`-th Adams operator).  Uses [`weylloop`](@ref) directly to avoid
materialising intermediate orbit vectors.  Shared by
[`freudenthal_formula`](@ref) and [`adams_operator`](@ref) so that only one
orbit-expansion closure is compiled.
"""
function _expand_dominant_orbits(
  dt::DynkinType, dom_mults::Dict{Vector{Int},BigInt}, k::Integer
)
  multiplicities = Dict{Vector{Int},BigInt}()
  for (μ_vec, m) in dom_mults
    iszero(m) && continue
    weylloop(dt, μ_vec) do w
      multiplicities[k * w] = m
    end
  end
  return multiplicities
end

function _dominant_character_type_data(dt::DynkinType)
  cached = @atomic :acquire dt.domdata
  cached === nothing || return cached
  R = dt.rank
  pos_roots = _rootdata(dt).positive_roots_list
  B, d = dt.bilinear, dt.symmetrizer
  α_w = [dt.cartan * α for α in pos_roots]
  α_dot_α = Int[sum(v[i] * B[i, j] * v[j] for i in 1:R, j in 1:R) for v in pos_roots]
  dα = [d .* α for α in pos_roots]
  max_level = maximum(sum, pos_roots)
  rbl = [Int[] for _ in 1:max_level]
  for (k, v) in enumerate(pos_roots)
    push!(rbl[sum(v)], k)
  end
  data = DominantCharacterTypeData(α_w, α_dot_α, dα, max_level, rbl)
  @atomic :release dt.domdata = data
  return data
end

"""
    dominant_character(λ::WeightLatticeElem) -> Dict{Vector{Int}, BigInt}

Compute the **dominant character** of the irreducible representation
``\\mathrm{V}(λ)`` using Freudenthal's recursion.

The result records the weight multiplicity on the unique dominant representative
of each Weyl orbit of weights in ``\\mathrm{V}(λ)``. It is a compact form of the
full weight character, not an irreducible decomposition.

This function computes the dominant character using Freudenthal's recursion formula
and returns a `Dict{Vector{Int}, BigInt}` with dominant weight coordinates as
keys and multiplicities as values. Multiplicities are stored as `BigInt` because
the Freudenthal recursion accumulates intermediates that exceed `typemax(Int64)`
for large representations such as ``\\mathrm{V}(ρ)`` of E₈.

Results are cached per highest weight; clear with [`clear_caches!`](@ref).

**Expanding the dominant character:**
- Use [`freudenthal_formula`](@ref) to expand the dominant character into
  the full character polynomial (all W-orbit members listed with their multiplicities).
- Use [`weight_multiplicity`](@ref) to query the multiplicity of a single weight without
  computing the entire W-orbit.

# Examples
```jldoctest
julia> using Semisimple

julia> ω1 = fundamental_weight(TypeA(2), 1);

julia> dc = dominant_character(ω1);

julia> length(dc)   # V(ω1) of A2 has 1 dominant weight
1

julia> dc[[1, 0]]   # multiplicity of ω1 itself
1

julia> adj = ω1 + fundamental_weight(TypeA(2), 2);

julia> dc_adj = dominant_character(adj);

julia> dc_adj[[0, 0]]   # zero weight multiplicity in adjoint
2
```
"""
dominant_character(λ::WeightLatticeElem) =
  Dict{Vector{Int},BigInt}(copy(μ) => m for (μ, m) in _dominant_character(λ))

# The cached dictionary itself, which must not be mutated, and neither must its keys.
function _dominant_character(λ::WeightLatticeElem)
  is_dominant(λ) || throw(ArgumentError("Weight must be dominant"))
  key = (λ.type, λ.vec)
  cached = get(_dominant_character_cache, key, nothing)
  cached === nothing || return cached
  # All terms of the Freudenthal sum Σ are nonnegative and
  # 2SΣ = m(μ)·S(|λ+ρ|² − |μ+ρ|²) ≤ dim V(λ)·S|λ+ρ|², so when that bound fits in
  # an Int, so does every intermediate of the recursion.
  bound = degree(λ) * _quadratic(λ.type.omega_form, λ.vec, length(λ.vec))
  T = bound <= typemax(Int) ? Int : BigInt
  result = _dominant_character_kernel(T, λ.vec, λ.type)
  _dominant_character_cache[key] = result
  return result
end

@inline function _quadratic(form::Matrix{Int}, μ, R::Int)
  s = 0
  @inbounds for j in 1:R, i in 1:R
    s += (μ[i] + 1) * form[i, j] * (μ[j] + 1)
  end
  s
end

function _dominant_character_kernel(
  ::Type{T}, λ_vec::Vector{Int}, dt::DynkinType
) where {T<:Integer}
  R = length(λ_vec)
  C, S, B_omega_S = dt.cartan, dt.omega_scale, dt.omega_form
  refl = _rootdata(dt).refl
  type_data = _dominant_character_type_data(dt)
  α_w, α_dot_α, dα = type_data.α_w, type_data.α_dot_α, type_data.dα
  dom_weights = _dominant_weights_kernel(λ_vec, dt, α_w)

  n_dom = length(dom_weights)
  dom_index = Dict{Vector{Int},Int}()
  sizehint!(dom_index, n_dom)
  for i in 1:n_dom
    dom_index[dom_weights[i]] = i
  end
  # The caller picks T: the inner sum Σ and the resulting multiplicities can
  # exceed typemax(Int64) for large representations (e.g. V(ρ) of E₈).
  dom_mults = zeros(T, n_dom)
  dom_mults[1] = one(T)

  n_pos = length(α_w)
  first_term_S = _quadratic(B_omega_S, λ_vec, R)
  v_work = Vector{Int}(undef, R)
  root_mults = Vector{Int}(undef, n_pos)

  for idx in 2:n_dom
    μ_vec = dom_weights[idx]
    Σ = zero(T)

    # merge W_μ-equivalent roots
    fill!(root_mults, 1)
    if any(iszero, μ_vec)
      for lev in 1:type_data.max_level, j in 1:R
        μ_vec[j] == 0 || continue
        for k in type_data.roots_by_level[lev]
          root_mults[k] == 0 && continue
          if α_w[k][j] < 0
            target = refl[j, k]
            if target != 0
              root_mults[target] += root_mults[k]
              root_mults[k] = 0
            end
          end
        end
      end
    end

    for k in 1:n_pos
      root_mults[k] == 0 && continue
      α, dα_k = α_w[k], dα[k]
      μ_dot_α = 0
      @inbounds for i in 1:R
        μ_dot_α += μ_vec[i] * dα_k[i]
      end
      n = 1
      while true
        # fold μ + nα into the dominant chamber
        @inbounds for i in 1:R
          v_work[i] = μ_vec[i] + n * α[i]
        end
        s = 1
        @inbounds while s <= R
          if v_work[s] < 0
            pairing = v_work[s]
            for jj in 1:R
              v_work[jj] -= pairing * C[jj, s]
            end
            s = 1
          else
            s += 1
          end
        end
        di = get(dom_index, v_work, 0)
        di == 0 && break
        if dom_mults[di] != 0
          Σ += root_mults[k] * dom_mults[di] * (μ_dot_α + n * α_dot_α[k])
        end
        n += 1
      end
    end

    if !iszero(Σ)
      denom_S = first_term_S - _quadratic(B_omega_S, μ_vec, R)
      iszero(denom_S) && throw(
        DomainError(
          μ_vec,
          "Freudenthal formula for type $dt and highest weight $λ_vec has zero denominator at μ=$μ_vec",
        ),
      )
      numerator = 2 * S * Σ
      mult, rem = divrem(numerator, denom_S)
      iszero(rem) || throw(
        DomainError(
          (numerator=numerator, denominator=denom_S),
          "Freudenthal formula for type $dt and highest weight $λ_vec gave a non-integer multiplicity at μ=$μ_vec: $numerator / $denom_S",
        ),
      )
      dom_mults[idx] = mult
    end
  end

  dom_result = Dict{Vector{Int},BigInt}()
  sizehint!(dom_result, n_dom)
  for idx in 1:n_dom
    iszero(dom_mults[idx]) && continue
    dom_result[dom_weights[idx]] = dom_mults[idx]
  end
  return dom_result
end

"""
    weight_multiplicity(λ::WeightLatticeElem, μ::WeightLatticeElem) -> BigInt

Return the multiplicity of weight `μ` in the irreducible representation
``\\mathrm{V}(λ)``, by looking up the dominant weight in the Weyl orbit of `μ` in
[`dominant_character`](@ref). The return type is `BigInt` because
multiplicities in large representations (e.g. ``\\mathrm{V}(ρ)`` of E₈) can
exceed `typemax(Int64)`.

# Examples
```jldoctest
julia> using Semisimple

julia> ω1 = fundamental_weight(TypeA(2), 1); ω2 = fundamental_weight(TypeA(2), 2);

julia> weight_multiplicity(ω1 + ω2, zero(ω1))   # zero weight of adjoint
2
```
"""
function weight_multiplicity(λ::WeightLatticeElem, μ::WeightLatticeElem)
  _same(λ.type, μ.type)
  return get(_dominant_character(λ), conjugate_dominant_weight(μ).vec, BigInt(0))
end

# ─── Brauer–Klimyk ───────────────────────────────────────────────────────────

# Fold under the dot action in place; returns the sign, or 0 on a wall.
@inline function _dot_reduce_fold!(v, C::Matrix{Int}, R::Int)
  ε = 1
  s = 1
  @inbounds while s <= R
    c = v[s]
    c == -1 && return 0
    if c <= -2
      ε = -ε
      pairing = c + 1
      for j in 1:R
        v[j] -= pairing * C[j, s]
      end
      s = 1
    else
      s += 1
    end
  end
  return ε
end

"""
    dot_reduce(λ::WeightLatticeElem) -> Tuple{Int, WeightLatticeElem}

Compute the "dot-action reduction" of `λ`:

Return `(ε, μ)` where:
- `μ` is the dominant weight such that `w ⋅ λ = μ` under the dot action
  `w ⋅ λ = w(λ + ρ) - ρ` for some Weyl group element `w`
- `ε = (-1)^{ℓ(w)}` is the sign of `w`, or `ε = 0` if `λ + ρ` is singular
  (lies on a Weyl chamber wall)

This is the key ingredient in the Brauer–Klimyk algorithm.
"""
function dot_reduce(λ::WeightLatticeElem)
  v = copy(λ.vec)
  ε = _dot_reduce_fold!(v, λ.type.cartan, length(v))
  ε == 0 && return (0, zero(λ))
  return (ε, _wle(λ.type, v))
end

# acc[key] += x for a workspace `key`, which is copied only when it is new.
# (A plain setindex! would replace the stored key by the workspace.)
function _accumulate!(acc::Dict{Vector{Int},T}, key::Vector{Int}, x::Integer) where {T}
  idx = Base.ht_keyindex(acc, key)
  if idx > 0
    @inbounds acc.vals[idx] += x
  else
    acc[copy(key)] = zero(T) + x
  end
  return nothing
end

function _collect_character(acc::Dict{Vector{Int},<:Integer}, dt::DynkinType)
  result = WeylCharacter(dt)
  for (k, v) in acc
    iszero(v) && continue
    result.terms[_wle(dt, k)] = Int(v)
  end
  return result
end

"""
    brauer_klimyk(char::Dict{Vector{Int}, <:Integer}, μ::WeightLatticeElem) -> WeylCharacter

Tensor the representation with weight multiplicities `char` (as from
[`freudenthal_formula`](@ref)) with the irreducible representation ``\\mathrm{V}(μ)``,
using the Brauer–Klimyk formula:

``\\mathrm{V} \\otimes \\mathrm{V}(μ) = \\sum_{\\text{weights } λ \\text{ of } \\mathrm{V}} m(λ) \\cdot ε(λ+μ) \\cdot \\mathrm{V}(ν(λ+μ))``

where `(ε, ν) = dot_reduce(μ + λ)`. Accepts `BigInt`-valued multiplicities (as
returned by [`freudenthal_formula`](@ref)); the resulting irreducible
multiplicities are stored as `Int` in the returned `WeylCharacter`, so this will
throw `InexactError` if any of them exceeds `typemax(Int64)`.
"""
function brauer_klimyk(char::Dict{Vector{Int},<:Integer}, μ::WeightLatticeElem)
  is_dominant(μ) || throw(ArgumentError("Weight μ must be dominant"))
  R, C = length(μ.vec), μ.type.cartan
  acc = Dict{Vector{Int},BigInt}()
  dr = Vector{Int}(undef, R)
  for (λ_vec, m) in char
    for j in 1:R
      dr[j] = μ.vec[j] + λ_vec[j]
    end
    ε = _dot_reduce_fold!(dr, C, R)
    ε == 0 || _accumulate!(acc, dr, ε * m)
  end
  return _collect_character(acc, μ.type)
end

"""
    _brauer_klimyk_dominant(dom_char::Dict{Vector{Int}, <:Integer}, μ::WeightLatticeElem) -> WeylCharacter

Like [`brauer_klimyk`](@ref), but takes a **dominant-only** character dict
(as returned by [`dominant_character`](@ref)) and expands Weyl orbits
on-the-fly using [`weylloop`](@ref). This avoids materializing the full
weight system and eliminates hash-set overhead for large orbits.

The Brauer–Klimyk formula is:
``\\mathrm{V} \\otimes \\mathrm{V}(μ) = \\sum_{\\text{dom. wts } λ_d} m(λ_d) \\sum_{w \\in W \\cdot λ_d} ε(w(λ_d)+μ) \\cdot \\mathrm{V}(ν(w(λ_d)+μ))``

Accepts `BigInt`-valued multiplicities; the resulting irreducible multiplicities
are stored as `Int` in the returned `WeylCharacter` and will throw
`InexactError` if any of them exceeds `typemax(Int64)`.
"""
function _brauer_klimyk_dominant(
  dom_char::Dict{Vector{Int},<:Integer}, μ::WeightLatticeElem
)
  is_dominant(μ) || throw(ArgumentError("Weight μ must be dominant"))
  # Every partial sum below is a signed sum over orbit points, hence bounded by
  # Σ|m|·|W|.  When that fits in an Int, so does everything we accumulate.
  bound = weyl_order(μ.type) * sum(m -> abs(BigInt(m)), values(dom_char); init=BigInt(0))
  T = bound <= typemax(Int) ? Int : BigInt
  return _brauer_klimyk_accumulate(T, dom_char, μ)
end

# Accumulates in `T`, which the caller must have checked to be large enough.
function _brauer_klimyk_accumulate(
  ::Type{T}, dom_char::Dict{Vector{Int},<:Integer}, μ::WeightLatticeElem
) where {T<:Integer}
  dt, μ_vec, R = μ.type, μ.vec, length(μ.vec)
  C = dt.cartan
  acc = Dict{Vector{Int},T}()
  dr = Vector{Int}(undef, R)
  for (λ_dom_vec, mult) in dom_char
    iszero(mult) && continue
    m = T(mult)
    weylloop(dt, λ_dom_vec) do orbit_wt
      @inbounds for j in 1:R
        dr[j] = μ_vec[j] + orbit_wt[j]
      end
      ε = _dot_reduce_fold!(dr, C, R)
      ε == 0 || _accumulate!(acc, dr, ε * m)
    end
  end
  return _collect_character(acc, μ.type)
end

# ─── Littlewood–Richardson (type A) ──────────────────────────────────────────

"""
    _weight_to_partition(λ::WeightLatticeElem) -> Vector{Int}

Convert a dominant weight in fundamental weight coordinates to a partition
with ``N+1`` parts (for ``\\mathrm{GL}_{N+1}``).

For ``\\mathrm{A}_N``, the dominant weight ``λ = (λ_1, …, λ_N)`` in the
fundamental weight basis corresponds to the partition
``μ = (μ_1 ≥ μ_2 ≥ ⋯ ≥ μ_N ≥ 0)`` where ``μ_i = λ_i + λ_{i+1} + ⋯ + λ_N``
(partial sums from right to left), with ``μ_{N+1} = 0``.
"""
function _weight_to_partition(λ::WeightLatticeElem)
  N = length(λ.vec)
  p = Vector{Int}(undef, N + 1)
  p[N + 1] = 0
  s = 0
  for i in N:-1:1
    s += λ.vec[i]
    p[i] = s
  end
  return p
end

"""
    _lr_coefficients(α::Vector{<:Integer}, β::Vector{<:Integer}, n::Integer) -> Dict{Vector{Int}, Int}

Compute all Littlewood–Richardson coefficients ``c^ν_{αβ}`` for partitions
`α` and `β`, where partitions have at most `n` parts.

Returns a dictionary mapping each partition `ν` (as `Vector{Int}`) to the
LR coefficient ``c^ν_{αβ}``.

The algorithm fills the skew shape ``ν / α`` with content `β` row by row,
enforcing:
1. **Semistandard**: entries weakly increase along rows, strictly increase
   down columns.
2. **Ballot (lattice word) condition**: reading the filling right-to-left,
   top-to-bottom, at every prefix the count of `j` ≥ count of `j+1`.

We enumerate valid fillings recursively row by row, which implicitly
determines the partition `ν`.
"""
function _lr_coefficients(α::Vector{<:Integer}, β::Vector{<:Integer}, n::Integer)
  α = copy(α)
  β = copy(β)

  # Trim trailing zeros from β
  while length(β) > 0 && β[end] == 0
    pop!(β)
  end

  total = sum(β; init=0)
  nβ = length(β)

  # Pad α to length n
  while length(α) < n
    push!(α, 0)
  end

  if total == 0 || nβ == 0
    return Dict{Vector{Int},Int}(copy(α) => 1)
  end

  result = Dict{Vector{Int},Int}()

  # We enumerate valid fillings of the skew shape ν/α row by row, choosing
  # labels column-by-column (left to right, weakly increasing). The partition ν
  # is determined implicitly by where each row stops.
  #
  # Ballot condition optimization: within a row, labels are weakly increasing
  # (left→right), so the reading word (right→left) is weakly decreasing. This
  # means all (j+1)-labels from a row are read before any j-labels. The ballot
  # condition can therefore be checked at row boundaries only:
  #   counts_prev[j] ≥ counts_prev[j+1] + row_count[j+1]  for each j
  # where counts_prev[j] is the total count of label j from previous rows,
  # and row_count[j+1] is the number of (j+1)-labels in the current row.

  function enumerate_rows!(
    result::Dict{Vector{Int},Int},
    row::Integer,
    counts::Vector{Int},      # counts[j] = total uses of label j in rows 1..row-1
    prev_labels::Vector{Int}, # prev_labels[c] = label at column c in row-1 (0 if none)
    ν_so_far::Vector{Int},    # ν[1..row-1]
    total_remaining::Integer,
  )
    if total_remaining == 0
      ν = copy(ν_so_far)
      for i in row:n
        push!(ν, α[i])
      end
      result[ν] = get(result, ν, 0) + 1
      return nothing
    end

    if row > n
      return nothing
    end

    # Upper bound on ν[row]: at most α[row] + remaining cells, and ≤ ν[row-1]
    max_ν_row = α[row] + total_remaining
    if row > 1
      max_ν_row = min(max_ν_row, ν_so_far[row - 1])
    end

    function fill_row!(
      col::Integer,             # current column to fill (1-indexed)
      min_label::Integer,       # weakly increasing: min label at this column
      row_counts::Vector{Int},  # row_counts[j] = #j's placed in this row so far
      remaining::Integer,
    )
      # Option 1: stop the row here (ν_row = col - 1)
      ν_row = col - 1
      if ν_row >= α[row] && (row == 1 || ν_row <= ν_so_far[row - 1])
        # Ballot condition: counts[j] ≥ counts[j+1] + row_counts[j+1]
        ballot_ok = true
        for j in 1:(nβ - 1)
          if counts[j] < counts[j + 1] + row_counts[j + 1]
            ballot_ok = false
            break
          end
        end

        if ballot_ok
          push!(ν_so_far, ν_row)

          for j in 1:nβ
            counts[j] += row_counts[j]
          end
          old_len = length(prev_labels)
          while length(prev_labels) < ν_row
            push!(prev_labels, 0)
          end

          enumerate_rows!(result, row + 1, counts, prev_labels, ν_so_far, remaining)

          # Restore state
          for j in 1:nβ
            counts[j] -= row_counts[j]
          end
          while length(prev_labels) > old_len
            pop!(prev_labels)
          end
          pop!(ν_so_far)
        end
      end

      (remaining == 0 || col > max_ν_row) && return nothing

      # Column-strict: label must exceed the label above
      col_min = col <= length(prev_labels) ? prev_labels[col] + 1 : 1
      effective_min = max(min_label, col_min)

      for j in effective_min:nβ
        row_counts[j] + counts[j] >= β[j] && continue

        row_counts[j] += 1
        old_prev = col <= length(prev_labels) ? prev_labels[col] : 0
        if col <= length(prev_labels)
          prev_labels[col] = j
        else
          while length(prev_labels) < col
            push!(prev_labels, 0)
          end
          prev_labels[col] = j
        end

        fill_row!(col + 1, j, row_counts, remaining - 1)

        prev_labels[col] = old_prev
        row_counts[j] -= 1
      end
    end

    row_counts = zeros(Int, nβ)
    fill_row!(α[row] + 1, 1, row_counts, total_remaining)
  end

  counts = zeros(Int, nβ)
  prev_labels = Int[]
  ν_so_far = Int[]
  enumerate_rows!(result, 1, counts, prev_labels, ν_so_far, total)

  return result
end

"""
    lr_tensor_product(λ::WeightLatticeElem, μ::WeightLatticeElem) -> WeylCharacter

Decompose ``\\mathrm{V}(λ) \\otimes \\mathrm{V}(μ)`` into irreducibles using
the Littlewood–Richardson rule. This is specific to type ``\\mathrm{A}`` and
is typically much faster than the general Brauer–Klimyk algorithm.

The algorithm converts highest weights to partitions, enumerates LR skew
tableaux of shape ``ν / α`` with content ``β`` (where ``α`` and ``β`` are the
partitions for ``λ`` and ``μ``), and reads off the multiplicities
``c^ν_{αβ}``.

# Examples
```jldoctest
julia> using Semisimple

julia> ω1 = fundamental_weight(TypeA(2), 1); ω2 = fundamental_weight(TypeA(2), 2);

julia> lr_tensor_product(ω1, ω1)
A2(2, 0) + A2(0, 1)

julia> lr_tensor_product(ω1, ω2)
A2(1, 1) + A2(0, 0)

julia> lr_tensor_product(ω1 + ω2, ω1)  # 8 ⊗ 3 in A2
A2(2, 1) + A2(1, 0) + A2(0, 2)
```
"""
function lr_tensor_product(λ::WeightLatticeElem, μ::WeightLatticeElem)
  isfam(_same(λ.type, μ.type), 'A') ||
    throw(ArgumentError("lr_tensor_product requires type A"))
  is_dominant(λ) || throw(ArgumentError("First weight must be dominant"))
  is_dominant(μ) || throw(ArgumentError("Second weight must be dominant"))
  N = rank(λ.type)
  result = WeylCharacter(λ.type)
  for (ν, c) in _lr_coefficients(_weight_to_partition(λ), _weight_to_partition(μ), N + 1)
    at(i) = i <= length(ν) ? ν[i] : 0
    w = _wle(λ.type, [at(i) - at(i + 1) for i in 1:N])
    result.terms[w] = get(result.terms, w, 0) + c
  end
  return result
end

# ─── Caches ──────────────────────────────────────────────────────────────────

_lru(frac, K, T) =
  LRU{K,T}(; maxsize=_cache_maxsize(_default_cache_budget(), frac), by=Base.summarysize)

const _PowerKey = Tuple{DynkinType,Union{Vector{Int},WeylCharacter},Int}
const _tensor_cache = _lru(
  _DEFAULT_TENSOR_FRAC, Tuple{DynkinType,Vector{Int},Vector{Int}}, WeylCharacter
)
const _dominant_character_cache = _lru(
  _DEFAULT_DOMINANT_FRAC, Tuple{DynkinType,Vector{Int}}, Dict{Vector{Int},BigInt}
)
const _symmetric_power_cache = _lru(_DEFAULT_SYM_POWER_FRAC, _PowerKey, WeylCharacter)
const _exterior_power_cache = _lru(_DEFAULT_EXT_POWER_FRAC, _PowerKey, WeylCharacter)

# Characters are mutable (`add!`, `addmul!`), so the caches store and return copies:
# a caller must not be able to change a cached result.  For the same reason a
# character used as a key is copied first.

"""
    tensor_product(λ::WeightLatticeElem, μ::WeightLatticeElem) -> WeylCharacter

Decompose the tensor product ``\\mathrm{V}(λ) \\otimes \\mathrm{V}(μ)`` into irreducibles using the
Brauer–Klimyk algorithm. The Freudenthal formula is applied to whichever
factor has smaller dimension, for efficiency. In type ``\\mathrm{A}`` the
Littlewood–Richardson rule is used instead, which is typically much faster.

# Examples
```jldoctest
julia> using Semisimple

julia> ω1 = fundamental_weight(TypeA(2), 1); ω2 = fundamental_weight(TypeA(2), 2);

julia> tensor_product(ω1, ω1)
A2(2, 0) + A2(0, 1)

julia> ω1 = fundamental_weight(TypeA(3), 1); tensor_product(ω1, ω1)
A3(2, 0, 0) + A3(0, 1, 0)
```
"""
function tensor_product(λ::WeightLatticeElem, μ::WeightLatticeElem)
  dt = _same(λ.type, μ.type)
  is_dominant(λ) || throw(ArgumentError("First weight must be dominant"))
  is_dominant(μ) || throw(ArgumentError("Second weight must be dominant"))
  a, b = λ.vec <= μ.vec ? (λ, μ) : (μ, λ)
  key = (dt, a.vec, b.vec)
  cached = get(_tensor_cache, key, nothing)
  cached === nothing || return copy(cached)
  result = if isfam(dt, 'A')
    lr_tensor_product(λ, μ)
  elseif degree(λ) <= degree(μ)
    _brauer_klimyk_dominant(_dominant_character(λ), μ)
  else
    _brauer_klimyk_dominant(_dominant_character(μ), λ)
  end
  _tensor_cache[key] = copy(result)
  return result
end

# ─── Duals and Adams operators ───────────────────────────────────────────────

"""
    dual(λ::WeightLatticeElem) -> WeightLatticeElem

Highest weight of the contragredient (dual) representation: `λ* = -w₀(λ)`.

# Examples
```jldoctest
julia> using Semisimple

julia> ω1 = fundamental_weight(TypeA(2), 1); ω2 = fundamental_weight(TypeA(2), 2);

julia> dual(ω1) == ω2
true

julia> [dual(fundamental_weight(TypeA(3), i)) for i in 1:3]
3-element Vector{WeightLatticeElem}:
 ω3
 ω2
 ω1
```
"""
dual(λ::WeightLatticeElem) = _wle(λ.type, λ.vec[λ.type.dual_permutation])
"""
    dual(V::WeylCharacter) -> WeylCharacter

Dual of a virtual character: each summand ``\\mathrm{V}(λ)`` maps to ``\\mathrm{V}(λ^*)``.

# Examples
```jldoctest
julia> using Semisimple

julia> ω1 = fundamental_weight(TypeA(2), 1);

julia> dual(WeylCharacter(ω1))
A2(0, 1)
```
"""
function dual(V::WeylCharacter)
  result = WeylCharacter(V.type)
  for (λ, m) in V.terms
    result.terms[dual(λ)] = m
  end
  return result
end

"""
    adams_operator(λ::WeightLatticeElem, k::Integer) -> Dict{Vector{Int}, BigInt}

Compute the `k`-th Adams operator ``ψ^k(\\mathrm{V}(λ))``, returned as a dictionary of
weight multiplicities (not decomposed into irreducibles).

The Adams operator scales every weight by `k`: if ``\\mathrm{V}(λ)`` has weight
multiplicity ``m(μ)``, then ``ψ^k(\\mathrm{V}(λ))`` has ``m(μ)`` at weight ``kμ``.
Multiplicities are stored as `BigInt` (propagated from
[`freudenthal_formula`](@ref)).

# Examples
```jldoctest
julia> using Semisimple

julia> m = adams_operator(fundamental_weight(TypeA(2), 1), 2);

julia> length(m), m[[2, 0]]
(3, 1)
```
"""
function adams_operator(λ::WeightLatticeElem, k::Integer)
  k >= 1 ||
    throw(ArgumentError("Adams operator index must be a positive integer, got k=$k"))
  return _expand_dominant_orbits(λ.type, _dominant_character(λ), k)
end

# ─── Symmetric and exterior powers: Newton–Girard ────────────────────────────

"""
    symmetric_power(λ::WeightLatticeElem, k::Integer) -> WeylCharacter

Compute the `k`-th symmetric power ``\\mathrm{Sym}^k \\mathrm{V}(λ)`` of the irreducible
representation with highest weight `λ`, using the Newton–Girard recurrence:

``k \\cdot \\mathrm{Sym}^k(\\mathrm{V}) = \\sum_{r=1}^{k} ψ^r(\\mathrm{V}) \\cdot \\mathrm{Sym}^{k-r}(\\mathrm{V})``

This is the representation-ring analogue of the classical identity
``k \\, h_k = \\sum_{r=1}^{k} p_r \\, h_{k-r}`` relating the complete
homogeneous symmetric polynomials ``h_k`` to the power-sum polynomials ``p_r``.
Here the Adams operator ``ψ^r`` plays the role of ``p_r``.

Results are memoized for efficiency in recursive calls.

# Examples
```jldoctest
julia> using Semisimple

julia> spin = fundamental_weight(TypeB(3), 3);  # B3 spin rep, dim 8

julia> Sym(6, spin)
B3(0, 0, 6) + B3(0, 0, 4) + B3(0, 0, 2) + B3(0, 0, 0)
```
"""
function symmetric_power(λ::WeightLatticeElem, k::Integer)
  is_dominant(λ) || throw(ArgumentError("Weight must be dominant"))
  k < 0 && return WeylCharacter(λ.type)
  k == 0 && return _unit_char(λ.type)
  k == 1 && return WeylCharacter(λ)
  key = (λ.type, λ.vec, Int(k))
  cached = get(_symmetric_power_cache, key, nothing)
  cached === nothing || return copy(cached)
  lower = [symmetric_power(λ, k - r) for r in 1:k]
  result = _newton_girard(_dominant_character(λ), lower, 1)
  _symmetric_power_cache[key] = copy(result)
  return result
end

# The k-th symmetric (ε = 1) or exterior (ε = -1) power of V by Newton–Girard:
#   k·Sₖ = Σᵣ εʳ⁻¹ ψʳ(V) ⊗ Sₖ₋ᵣ,   r = 1, …, k
# `dom_mults` holds the multiplicities of the dominant weights of V, and `lower[r]` is
# Sₖ₋ᵣ, so one method serves both kinds of powers, of irreducible and of virtual
# characters.
function _newton_girard(
  dom_mults::Dict{Vector{Int},BigInt}, lower::Vector{WeylCharacter}, ε::Int
)
  k = length(lower)
  result = WeylCharacter(first(lower).type)
  adams = Dict{Vector{Int},BigInt}()
  sizehint!(adams, length(dom_mults))
  for r in 1:k
    # ψʳ multiplies every weight by r, so dominant weights stay dominant.
    empty!(adams)
    for (μ, m) in dom_mults
      adams[r * μ] = m
    end
    c = isodd(r) ? 1 : ε
    for (μ, m) in lower[r].terms
      addmul!(result, _brauer_klimyk_dominant(adams, μ), c * m)
    end
  end
  return _newton_girard_divide!(result, k)
end

# Multiplicities of the dominant weights of a virtual character.
function _dominant_multiplicities(V::WeylCharacter)
  result = Dict{Vector{Int},BigInt}()
  for (λ, m_λ) in V.terms, (μ, m_μ) in _dominant_character(λ)
    result[μ] = get(result, μ, BigInt(0)) + m_λ * m_μ
  end
  return result
end

"""
    symmetric_power(V::WeylCharacter, k::Integer) -> WeylCharacter

Compute the `k`-th symmetric power ``\\mathrm{Sym}^k(V)`` of a virtual character `V`.

For an irreducible character ``V = \\mathrm{V}(λ)`` this delegates to the
weight-level [`symmetric_power(λ, k)`](@ref). For a general virtual character
``V = \\sum_i m_i \\mathrm{V}(λ_i)`` the Newton–Girard recurrence is applied at the
level of characters, with the Adams operator applied component-wise:

``k \\cdot \\mathrm{Sym}^k(V) = \\sum_{r=1}^{k} ψ^r(V) \\cdot \\mathrm{Sym}^{k-r}(V)``

Results are memoized.

# Examples
```jldoctest
julia> using Semisimple

julia> ω1 = fundamental_weight(TypeA(2), 1);

julia> V = WeylCharacter(ω1);

julia> symmetric_power(V, 2)
A2(2, 0)

julia> symmetric_power(V, 3)
A2(3, 0)

julia> symmetric_power(V, 0) == WeylCharacter(zero(ω1))
true

julia> # Sym²(V ⊕ V) = 3·Sym²V ⊕ ⋀²V (dimension identity: C(6+1,2) = 21)
       symmetric_power(2 * V, 2) == 3 * symmetric_power(V, 2) + exterior_power(V, 2)
true
```
"""
function symmetric_power(V::WeylCharacter, k::Integer)
  k < 0 && return WeylCharacter(V.type)
  k == 0 && return _unit_char(V.type)
  k == 1 && return copy(V)
  is_irreducible(V) && return symmetric_power(highest_weight(V), k)
  key = (V.type, V, Int(k))
  cached = get(_symmetric_power_cache, key, nothing)
  cached === nothing || return copy(cached)
  lower = [symmetric_power(V, k - r) for r in 1:k]
  result = _newton_girard(_dominant_multiplicities(V), lower, 1)
  _symmetric_power_cache[(V.type, copy(V), Int(k))] = copy(result)
  return result
end

"""
    exterior_power(λ::WeightLatticeElem, k::Integer) -> WeylCharacter

Compute the `k`-th exterior power ``\\bigwedge^k \\mathrm{V}(λ)`` of the irreducible
representation with highest weight `λ`, using the Newton–Girard recurrence:

``k \\cdot \\bigwedge\\nolimits^k(\\mathrm{V}) = \\sum_{r=1}^{k} (-1)^{r-1} ψ^r(\\mathrm{V}) \\cdot \\bigwedge\\nolimits^{k-r}(\\mathrm{V})``

This is the representation-ring analogue of the classical identity
``k \\, e_k = \\sum_{r=1}^{k} (-1)^{r-1} p_r \\, e_{k-r}`` relating the
elementary symmetric polynomials ``e_k`` to the power-sum polynomials ``p_r``.
Here the Adams operator ``ψ^r`` plays the role of ``p_r``.

Results are memoized for efficiency in recursive calls.

# Examples
```jldoctest
julia> using Semisimple

julia> spin = fundamental_weight(TypeB(3), 3);  # B3 spin rep, dim 8

julia> ⋀(6, spin)
B3(1, 0, 0) + B3(0, 1, 0)
```
"""
function exterior_power(λ::WeightLatticeElem, k::Integer)
  is_dominant(λ) || throw(ArgumentError("Weight must be dominant"))
  k < 0 && return WeylCharacter(λ.type)
  k == 0 && return _unit_char(λ.type)
  k == 1 && return WeylCharacter(λ)
  k > degree(λ) && return WeylCharacter(λ.type)
  key = (λ.type, λ.vec, Int(k))
  cached = get(_exterior_power_cache, key, nothing)
  cached === nothing || return copy(cached)
  lower = [exterior_power(λ, k - r) for r in 1:k]
  result = _newton_girard(_dominant_character(λ), lower, -1)
  _exterior_power_cache[key] = copy(result)
  return result
end

"""
    exterior_power(V::WeylCharacter, k::Integer) -> WeylCharacter

Compute the `k`-th exterior power ``\\bigwedge^k(V)`` of a virtual character `V`.

For an irreducible character ``V = \\mathrm{V}(λ)`` this delegates to the
weight-level [`exterior_power(λ, k)`](@ref). For a general virtual character
``V = \\sum_i m_i \\mathrm{V}(λ_i)`` the Newton–Girard recurrence is applied at the
level of characters, with the Adams operator applied component-wise:

``k \\cdot \\bigwedge\\nolimits^k(V) = \\sum_{r=1}^{k} (-1)^{r-1} ψ^r(V) \\cdot \\bigwedge\\nolimits^{k-r}(V)``

Results are memoized.

# Examples
```jldoctest
julia> using Semisimple

julia> ω1 = fundamental_weight(TypeA(3), 1);

julia> V = WeylCharacter(ω1);

julia> exterior_power(V, 2)
A3(0, 1, 0)

julia> exterior_power(V, 4)   # top exterior power = trivial (det)
A3(0, 0, 0)

julia> exterior_power(V, 5)   # exceeds dimension = 0
0

julia> exterior_power(V, 2) == exterior_power(ω1, 2)
true
```
"""
function exterior_power(V::WeylCharacter, k::Integer)
  k < 0 && return WeylCharacter(V.type)
  k == 0 && return _unit_char(V.type)
  k == 1 && return copy(V)
  is_irreducible(V) && return exterior_power(highest_weight(V), k)
  key = (V.type, V, Int(k))
  cached = get(_exterior_power_cache, key, nothing)
  cached === nothing || return copy(cached)
  lower = [exterior_power(V, k - r) for r in 1:k]
  result = _newton_girard(_dominant_multiplicities(V), lower, -1)
  _exterior_power_cache[(V.type, copy(V), Int(k))] = copy(result)
  return result
end

function _newton_girard_divide!(result::WeylCharacter, k::Integer)
  for (λ, c) in result.terms
    q, r = divrem(c, k)
    iszero(r) || throw(
      DomainError(
        (coefficient=c, divisor=k),
        "Newton–Girard recurrence produced a non-integer coefficient at highest weight $λ: $c / $k",
      ),
    )
    result.terms[λ] = q
  end
  return result
end

"""
    Sym(k::Integer, λ::WeightLatticeElem) -> WeylCharacter
    Sym(k::Integer, V::WeylCharacter) -> WeylCharacter

Compute the `k`-th symmetric power.  Shorthand for [`symmetric_power`](@ref).

# Examples
```jldoctest
julia> using Semisimple

julia> ω1 = fundamental_weight(TypeA(2), 1);

julia> Sym(2, ω1)
A2(2, 0)

julia> V = WeylCharacter(ω1);

julia> Sym(2, V)
A2(2, 0)

julia> Sym(2, V) == Sym(2, ω1)
true

julia> degree(highest_weight(Sym(3, V)))
10
```
"""
Sym(k::Integer, λ) = symmetric_power(λ, k)
"""
    ⋀(k::Integer, λ::WeightLatticeElem) -> WeylCharacter
    ⋀(k::Integer, V::WeylCharacter) -> WeylCharacter

Compute the `k`-th exterior power.  Shorthand for [`exterior_power`](@ref).

# Examples
```jldoctest
julia> using Semisimple

julia> ω1 = fundamental_weight(TypeA(3), 1);

julia> ⋀(2, ω1) == WeylCharacter(fundamental_weight(TypeA(3), 2))
true

julia> V = WeylCharacter(ω1);

julia> ⋀(2, V) == WeylCharacter(fundamental_weight(TypeA(3), 2))
true
```
"""
⋀(k::Integer, λ) = exterior_power(λ, k)

# ─── Plethysm ────────────────────────────────────────────────────────────────

"""
    _partitions(n::Integer) -> Vector{Vector{Int}}

Generate all partitions of `n` in decreasing order.
"""
function _partitions(n::Integer)
  result = Vector{Vector{Int}}()
  _partitions_recurse!(result, Int[], n, n)
  return result
end

function _partitions_recurse!(
  result::Vector{Vector{Int}}, prefix::Vector{Int}, n::Integer, max_part::Integer
)
  if n == 0
    push!(result, copy(prefix))
    return nothing
  end
  for k in min(n, max_part):-1:1
    push!(prefix, k)
    _partitions_recurse!(result, prefix, n - k, k)
    pop!(prefix)
  end
end

# ─── Conjugacy class size ────────────────────────────────────────────────────

"""
    _classord(κ::Vector{Int}) -> BigInt

Compute the size of the conjugacy class in ``S_n`` corresponding to cycle
type ``κ``:

``|\\mathrm{Cl}(κ)| = \\frac{n!}{\\prod_{k>0} k^{c_k(κ)} \\cdot c_k(κ)!}``

where ``c_k(κ)`` is the number of parts of ``κ`` equal to ``k``.
The parts of `κ` must be in weakly decreasing order.
"""
function _classord(κ::Vector{<:Integer})
  x = BigInt(1)
  n = 0
  prev = 0
  f = 1
  for k in κ
    k <= 0 && break
    for j in 1:k
      n += 1
      x *= n  # extend n! in numerator
    end
    x = div(x, k)  # contribution to k^{c_k} in denominator
    if k != prev
      f = 1
      prev = k
    else
      f += 1
      x = div(x, f)  # contribution to c_k! in denominator
    end
  end
  return x
end

# ─── Murnaghan–Nakayama rule ────────────────────────────────────────────────

"""
    _mn_char_val(λ::Vector{Int}, μ::Vector{Int}) -> BigInt

Compute the irreducible ``S_n``-character value ``χ^λ(μ)`` using the
Murnaghan–Nakayama rule.

Both `λ` and `μ` are partitions of ``n`` with parts in weakly decreasing order.

The algorithm represents the Young diagram of ``λ`` as a Maya diagram
(edge sequence of horizontal/vertical steps), then recursively removes
rim hooks of the sizes given by the parts of ``μ`` (largest first).
"""
function _mn_char_val(λ::Vector{<:Integer}, μ::Vector{<:Integer})
  n = sum(λ)
  n == 0 && return BigInt(1)

  l = length(λ)
  while l > 0 && λ[l] == 0
    l -= 1
  end
  l == 0 && return BigInt(0)

  m = length(μ)
  while m > 0 && μ[m] == 0
    m -= 1
  end

  # d = width of Maya diagram = λ[1] + l
  d = λ[1] + l

  # Build edge sequence: traverse from bottom-left to top-right of Young diagram
  # edge[j] = true (vert) or false (hor)
  edge = Vector{Bool}(undef, d)
  j = 1
  r = l
  c = 0
  while r >= 1
    while c < λ[r]
      edge[j] = false  # horizontal
      j += 1
      c += 1
    end
    edge[j] = true  # vertical
    j += 1
    r -= 1
  end

  # m2 = number of parts of μ that are >= 2
  m2 = m
  while m2 > 0 && μ[m2] <= 1
    m2 -= 1
  end

  λ_prime = Vector{Int}(undef, l)
  return _mn_recurse!(edge, μ, m2, d, l, λ_prime, 1, 0)
end

"""
Recursive Murnaghan–Nakayama: remove rim hooks of sizes μ[i], μ[i+1], …
from the Maya diagram `edge`, tracking leg-length parity in `k`.
"""
function _mn_recurse!(
  edge::Vector{Bool}, μ::Vector{<:Integer}, m2::Integer, d::Integer, l::Integer,
  λ_prime::Vector{Int}, i::Integer, k::Integer,
)
  if i > m2
    # All parts >= 2 placed; count remaining 1-hooks via hook-length formula
    r_conj = l
    c_conj = 0
    for jj in 1:d
      r_conj < 1 && break
      if edge[jj]
        r_conj -= 1
        λ_prime[r_conj + 1] = c_conj
      else
        c_conj += 1
      end
    end
    nt = _n_tableaux(λ_prime, l)
    return isodd(k) ? -nt : nt
  end

  r_hook = μ[i]
  value = BigInt(0)

  # Count vertical edges in positions 2..r_hook (initial leg length for j=1)
  leg = 0
  for jj in 2:min(r_hook, d)
    leg += edge[jj] ? 1 : 0
  end

  for j in 1:(d - r_hook)
    if !edge[j] && edge[j + r_hook]
      # Remove hook: swap edges
      edge[j] = true
      edge[j + r_hook] = false
      value += _mn_recurse!(edge, μ, m2, d, l, λ_prime, i + 1, k + leg)
      # Restore hook
      edge[j] = false
      edge[j + r_hook] = true
    end
    # Slide leg-length window: add edge entering on right, remove on left
    # C: k += edge[j+r] - edge[j+1]  (0-indexed j maps to 1-indexed j)
    leg += (edge[j + r_hook] ? 1 : 0) - (edge[j + 1] ? 1 : 0)
  end

  return value
end

"""
    _n_tableaux(λ::Vector{<:Integer}, l::Integer) -> BigInt

Compute the number of standard Young tableaux of shape ``λ`` using the
hook-length formula:

``f^λ = \\frac{n!}{\\prod_{\\text{boxes}} h(b)}``

`l` is the number of (nonzero) rows.
"""
function _n_tableaux(λ::Vector{<:Integer}, l::Integer)
  while l > 1 && λ[l] == 0
    l -= 1
  end
  l <= 0 && return BigInt(1)
  λ[1] == 0 && return BigInt(1)

  h = zeros(Int, λ[1])  # accumulated column heights
  res = BigInt(1)
  k = 0

  for i in l:-1:1
    li = λ[i]
    # Multiply by k+1, k+2, ..., k+li (extending the factorial)
    for j in 1:li
      k += 1
      res *= k
    end
    # Divide by hook lengths for this row
    for j in 1:li
      h[j] += 1
      hook = h[j] + li - j
      res = div(res, hook)
    end
  end

  return res
end

"""
    plethysm(λ::Vector{<:Integer}, μ::WeightLatticeElem) -> WeylCharacter

Compute the plethysm ``s_λ(\\mathrm{V}(μ))``, where ``λ`` is a partition of ``n``
(parts in weakly decreasing order) and ``\\mathrm{V}(μ)`` is the irreducible
representation with highest weight ``μ``.

The Schur functor ``s_λ`` generalises symmetric and exterior powers:
  - ``s_{(n)} = \\mathrm{Sym}^n``
  - ``s_{(1,1,…,1)} = \\bigwedge^n``

Uses the Murnaghan–Nakayama rule for ``S_n`` characters and the formula:

```math
s_λ(\\mathrm{V}) = \\frac{1}{n!} \\sum_{κ \\vdash n} χ^λ(κ) \\cdot |\\mathrm{Cl}(κ)| \\cdot ψ^{κ_1}(\\mathrm{V}) \\otimes \\cdots \\otimes ψ^{κ_m}(\\mathrm{V})
```

# Examples
```jldoctest
julia> using Semisimple

julia> ω1 = fundamental_weight(TypeA(3), 1);

julia> plethysm([2], ω1) == Sym(2, ω1)
true

julia> plethysm([1, 1], ω1) == ⋀(2, ω1)
true

julia> plethysm([2, 1], ω1)  # Mixed symmetry: S_{(2,1)} functor
A3(1, 1, 0)
```
"""
function plethysm(λ::Vector{<:Integer}, μ::WeightLatticeElem)
  is_dominant(μ) || throw(ArgumentError("Weight must be dominant"))
  all(>=(0), λ) || throw(ArgumentError("Partition parts must be non-negative"))
  issorted(λ; rev=true) ||
    throw(ArgumentError("Partition must be in weakly decreasing order"))
  n = sum(λ)
  n == 0 && return _unit_char(μ.type)
  n == 1 && return WeylCharacter(μ)
  dom_mults = _dominant_character(μ)
  adams = [Dict(i * ν => m for (ν, m) in dom_mults) for i in 1:n]
  big_result = Dict{WeightLatticeElem,BigInt}()
  for κ in _partitions(n)
    coeff = _mn_char_val(λ, κ) * _classord(κ)
    iszero(coeff) && continue
    prod = _vdecomp(μ.type, adams[κ[1]])
    for j in 2:length(κ)
      prod = _tensor_characters(prod, _vdecomp(μ.type, adams[κ[j]]))
    end
    for (ν, m) in prod.terms
      big_result[ν] = get(big_result, ν, BigInt(0)) + coeff * m
    end
  end
  n_fac = factorial(big(n))
  result = WeylCharacter(μ.type)
  for (ν, val) in big_result
    q, r = divrem(val, n_fac)
    iszero(r) || throw(
      DomainError(
        (coefficient=val, divisor=n_fac),
        "Plethysm for partition $λ and highest weight $μ produced a non-integer coefficient at $ν: $val / $n_fac",
      ),
    )
    iszero(q) || (result.terms[ν] = Int(q))
  end
  return result
end

"""
    _vdecomp(DT::DynkinType, dom_char::Dict{Vector{Int},<:Integer}) -> WeylCharacter
Virtual decomposition: given a character as a dict of weight multiplicities
(dominant weights only, as produced by Adams operators), decompose into
irreducibles using the Weyl orbit / alternating-dominant method.

This is the analogue of LiE's `Vdecomp` function.
"""
function _vdecomp(dt::DynkinType, dom_char::Dict{Vector{Int},<:Integer})
  result = WeylCharacter(dt)
  zero_wt = WeightLatticeElem(dt)
  for (ν, m) in dom_char
    iszero(m) && continue
    add!(result, _brauer_klimyk_dominant(Dict(ν => m), zero_wt))
  end
  return result
end

"""
    _tensor_characters(V::WeylCharacter, W::WeylCharacter) -> WeylCharacter

Tensor product of two virtual characters (each decomposed into irreducibles).
"""
function _tensor_characters(V::WeylCharacter, W::WeylCharacter)
  result = WeylCharacter(V.type)
  for (λ, m_λ) in V.terms, (μ, m_μ) in W.terms
    addmul!(
      result,
      _brauer_klimyk_dominant(_dominant_character(λ), μ),
      Base.checked_mul(m_λ, m_μ),
    )
  end
  return result
end

# ─── Reconstruction from weights ─────────────────────────────────────────────

"""
    character_from_weights(DT::DynkinType, multiplicities::Dict{Vector{Int}, <:Integer}) -> WeylCharacter

Given a dictionary of weight multiplicities (as from Freudenthal), decompose
the representation into a formal sum of irreducibles (a virtual character if
some multiplicities are negative).

Uses the "peeling" algorithm: at each step find the dominant weight with the
largest root-basis height `ht_root(λ) = (col-sums of C⁻¹)·λ` (with ties
broken in favour of dominant weights — necessary for minuscule representations
of simply-laced types), subtract the Freudenthal multiplicities of that
irreducible, and repeat until `mults` is empty.

The root-basis height is the unique correct linear height for the peeling order:
it is strictly positive on positive roots, strictly larger on the dominant
weight of each Weyl orbit than on any non-dominant orbit member, and handles
all Lie types (including G₂ where the Cartan symmetrizer gives the wrong order).

# Examples
```jldoctest
julia> using Semisimple

julia> ω1 = fundamental_weight(TypeA(2), 1);

julia> character_from_weights(TypeA(2), freudenthal_formula(ω1))
A2(1, 0)
```
"""
function character_from_weights(
  dt::DynkinType, multiplicities::Dict{<:AbstractVector{Int},<:Integer}
)
  R = dt.rank
  all(k -> length(k) == R, keys(multiplicities)) ||
    throw(ArgumentError("every weight must have $R coordinates for type $dt"))
  mults = Dict{Vector{Int},BigInt}(Vector{Int}(k) => v for (k, v) in multiplicities)
  Cinv = dt.cartan_inv
  col_sums = [sum(Cinv[j, i] for j in 1:R) for i in 1:R]
  score(λ) = (sum(col_sums[i] * λ[i] for i in 1:R), all(>=(0), λ) ? 1 : 0)
  result = WeylCharacter(dt)
  while !isempty(mults)
    best = argmax(score, keys(mults))
    all(>=(0), best) || throw(
      ArgumentError(
        "character_from_weights for type $dt expected Weyl-invariant multiplicities, but the highest remaining weight $(_wle(dt, best)) is not dominant"
      ),
    )
    coeff = mults[best]
    best_wt = _wle(dt, best)
    result.terms[best_wt] = get(result.terms, best_wt, 0) + Int(coeff)
    delete!(mults, best)
    for (μ, m) in freudenthal_formula(best_wt)
      μ == best && continue
      new_m = get(mults, μ, BigInt(0)) - coeff * m
      if iszero(new_m)
        delete!(mults, μ)
      else
        mults[μ] = new_m
      end
    end
  end
  filter!(p -> !iszero(p.second), result.terms)
  return result
end

# ─── Invariants ──────────────────────────────────────────────────────────────

function _theta(λ::WeightLatticeElem)
  RS = RootSystem(λ.type)
  WeightLatticeElem(highest_root(RS))
end

"""
    dynkin_index(λ::WeightLatticeElem) -> Rational{BigInt}

Compute the Dynkin index of the irreducible representation ``\\mathrm{V}(λ)``:

```math
\\ell(λ) = \\frac{\\dim \\mathrm{V}(λ)}{2 \\dim \\mathfrak{g}} \\cdot (λ,\\, λ + 2ρ)
```

where `ρ` is the Weyl vector, `\\dim \\mathfrak{g}` is the dimension of the Lie
algebra, and the bilinear form is normalized so long roots have squared length
2.

For the adjoint representation, the Dynkin index equals the dual Coxeter number.
The result is always a non-negative half-integer.

Only defined for simple types: a representation of a product has one index for each
simple factor, so product types throw an `ArgumentError`.

# Examples
```jldoctest
julia> using Semisimple

julia> dynkin_index(fundamental_weight(TypeA(2), 1))
1//2

julia> dynkin_index(fundamental_weight(TypeE(8), 8))
30//1
```
"""
function dynkin_index(λ::WeightLatticeElem)
  is_simple(λ.type) || throw(
    ArgumentError("the Dynkin index is only defined for simple types, got $(λ.type)")
  )
  is_dominant(λ) || throw(ArgumentError("Weight must be dominant"))
  iszero(λ) && return Rational{BigInt}(0)
  θ = _theta(λ)
  numer = Rational{BigInt}(degree(λ)) * dot(λ, λ + 2 * weyl_vector(λ.type))
  return numer // (Rational{BigInt}(dimension(λ.type)) * dot(θ, θ))
end

"""
    casimir_eigenvalue(λ::WeightLatticeElem) -> Rational{Int}

Compute the eigenvalue of the quadratic Casimir operator on the irreducible
representation ``\\mathrm{V}(λ)``:

```math
c(λ) = \\frac{2\\,(λ,\\, λ + 2ρ)}{(θ, θ)}
```

where ``(\\cdot,\\cdot)`` is the Cartan bilinear form and ``θ`` is the
highest root. The normalization ensures long roots have squared length 2.
For a product type this is done on each simple factor, and the eigenvalues add up.

# Examples
```jldoctest
julia> using Semisimple

julia> casimir_eigenvalue(fundamental_weight(TypeA(2), 1))
8//3

julia> casimir_eigenvalue(fundamental_weight(TypeB(3), 3))
21//4
```
"""
function casimir_eigenvalue(λ::WeightLatticeElem)
  is_dominant(λ) || throw(ArgumentError("Weight must be dominant"))
  dt = λ.type
  if !is_simple(dt)
    offsets = component_offsets(dt)
    return sum(1:n_components(dt)) do i
      T = component_type(dt, i)
      casimir_eigenvalue(_wle(T, λ.vec[(offsets[i] + 1):(offsets[i] + rank(T))]))
    end
  end
  θ = _theta(λ)
  return 2 * dot(λ, λ + 2 * weyl_vector(λ.type)) // dot(θ, θ)
end

"""
    congruency_class(λ::WeightLatticeElem) -> Union{Int, Tuple{Int,Int}}

Compute the congruency class of the irreducible representation
``\\mathrm{V}(λ)``. Two representations belong to the same congruency class
if and only if their difference of highest weights lies in the root lattice.

The return value depends on the Lie algebra type:
- ``\\mathrm{A}_N``: an integer in ``0, 1, \\ldots, N`` (mod ``N+1``)
- ``\\mathrm{B}_N``: an integer in ``\\{0, 1\\}`` (mod 2)
- ``\\mathrm{C}_N``: an integer in ``\\{0, 1\\}`` (mod 2)
- ``\\mathrm{D}_N`` (``N`` even): a tuple ``(a, b)`` with ``a, b \\in \\{0,1\\}`` (center ``\\mathbb{Z}/2 \\times \\mathbb{Z}/2``)
- ``\\mathrm{D}_N`` (``N`` odd): an integer in ``\\{0, 1, 2, 3\\}`` (center ``\\mathbb{Z}/4``)
- ``\\mathrm{E}_6``: an integer in ``\\{0, 1, 2\\}`` (mod 3)
- ``\\mathrm{E}_7``: an integer in ``\\{0, 1\\}`` (mod 2)
- ``\\mathrm{E}_8, \\mathrm{F}_4, \\mathrm{G}_2``: always ``0`` (trivial center)

# Examples
```jldoctest
julia> using Semisimple

julia> congruency_class(fundamental_weight(TypeA(2), 1))
1

julia> congruency_class(fundamental_weight(TypeD(4), 1))
(1, 1)
```
"""
function congruency_class(λ::WeightLatticeElem)
  is_simple(λ.type) ||
    throw(ArgumentError("congruency_class requires a simple Dynkin type"))
  c, N = only(λ.type.factors)
  v = λ.vec
  c == 'A' && return mod(sum(i * v[i] for i in 1:N), N + 1)
  c == 'B' && return mod(v[N], 2)
  c == 'C' && return mod(sum(v[i] for i in 1:2:N), 2)
  if c == 'D'
    if iseven(N)
      a = sum(v[i] for i in 1:2:(N - 1))
      b = sum(v[i] for i in 1:2:(N - 3); init=0) + v[N]
      return (mod(a, 2), mod(b, 2))
    end
    return mod(sum(mod(2i, 4) * v[i] for i in 1:(N - 2)) + v[N - 1] + 3 * v[N], 4)
  end
  c == 'E' && N == 6 && return mod(v[1] + 2 * v[3] + v[5] + 2 * v[6], 3)
  c == 'E' && N == 7 && return mod(v[2] + v[5] + v[7], 2)
  return 0
end

"""
    is_self_dual(λ::WeightLatticeElem) -> Bool

Return `true` if the irreducible representation ``\\mathrm{V}(λ)`` is
isomorphic to its dual ``\\mathrm{V}(λ)^*``, i.e. if ``λ = -w_0(λ)``.

# Examples
```jldoctest
julia> using Semisimple

julia> is_self_dual(fundamental_weight(TypeA(2), 1))
false

julia> is_self_dual(WeightLatticeElem(TypeA(2), [1, 1]))
true

julia> is_self_dual(fundamental_weight(TypeB(3), 1))
true
```
"""
is_self_dual(λ::WeightLatticeElem) = dual(λ) == λ

"""
    frobenius_schur_indicator(λ::WeightLatticeElem) -> Int

Compute the Frobenius–Schur indicator of the irreducible representation
``\\mathrm{V}(λ)``:

- `1` if ``\\mathrm{V}(λ)`` is **real** (orthogonal): admits an invariant symmetric bilinear form
- `-1` if ``\\mathrm{V}(λ)`` is **pseudoreal** (quaternionic/symplectic): admits an invariant skew-symmetric bilinear form
- `0` if ``\\mathrm{V}(λ)`` is **complex**: not self-dual

For a self-dual representation, the indicator is ``(-1)^{⟨δ, λ⟩}``
where ``δ = ∑_{α > 0} α^∨`` is twice the dual Weyl vector and
``⟨α_i^∨, λ⟩ = λ_i`` is the natural pairing.

# Examples
```jldoctest
julia> using Semisimple

julia> frobenius_schur_indicator(fundamental_weight(TypeA(2), 1))
0

julia> frobenius_schur_indicator(WeightLatticeElem(TypeA(2), [1, 1]))
1

julia> frobenius_schur_indicator(fundamental_weight(TypeC(2), 1))
-1
```
"""
function frobenius_schur_indicator(λ::WeightLatticeElem)
  is_self_dual(λ) || return 0
  RS = RootSystem(λ.type)
  s = sum(cr[i] * λ.vec[i] for cr in RS.positive_coroots_list, i in 1:length(λ.vec))
  return iseven(s) ? 1 : -1
end

"""
    adjoint_representation(DT::DynkinType) -> WeylCharacter

Return the character of the adjoint representation of the Lie algebra of type `DT`.
The highest weight is the highest root `θ`.

For a simple type, the adjoint is a single irreducible. For a product type
`DT = T₁ × T₂ × ⋯`, the adjoint is the direct sum of the factor adjoints, each
embedded in the product weight space with zeros in the other factor slots.

# Examples
```jldoctest
julia> using Semisimple

julia> degree(adjoint_representation(TypeA(3)))
15

julia> degree(adjoint_representation(TypeE(8)))
248

julia> PDT = ProductDynkinType(TypeA(2),TypeB(2));

julia> degree(adjoint_representation(PDT))
18

julia> adjoint_representation(PDT)
A2 × B2(1, 1, 0, 0) + A2 × B2(0, 0, 0, 2)
```
"""
function adjoint_representation(dt::DynkinType)
  result = WeylCharacter(dt)
  offset = 0
  for T in simple_factors(dt)
    θ = coefficients(WeightLatticeElem(highest_root(RootSystem(T))))
    full = zeros(Int, dt.rank)
    full[(offset + 1):(offset + T.rank)] = θ
    add!(result, WeylCharacter(WeightLatticeElem(dt, full)))
    offset += T.rank
  end
  return result
end
