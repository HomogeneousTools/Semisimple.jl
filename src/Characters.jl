# ═══════════════════════════════════════════════════════════════════════════════
#  Weyl characters — elements of the representation ring (Grothendieck ring)
#
#  A WeylCharacter is a formal ℤ-linear combination of irreducible
#  representations, encoded as Dict{WeightLatticeElem{DT,R}, Int} mapping
#  dominant highest weights (in fundamental weight coordinates) to multiplicities.
#
#  Key algorithms:
#    • Freudenthal's formula — weight multiplicities of an irreducible
#    • Brauer–Klimyk — tensor product of a character with an irreducible
#    • Adams operators — ψᵏ via Freudenthal + weight scaling
#    • Symmetric / exterior powers — Newton–Girard recurrence
# ═══════════════════════════════════════════════════════════════════════════════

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

# ═══════════════════════════════════════════════════════════════════════════════
#  WeylCharacter{DT,R} — element of the representation ring
# ═══════════════════════════════════════════════════════════════════════════════

"""
    WeylCharacter{DT,R}

An element of the representation ring (Grothendieck ring) of a semisimple
Lie algebra of Dynkin type `DT` with rank `R`.

Computationally, this is stored as a `Dict{WeightLatticeElem{DT,R}, Int}`
mapping dominant highest weights to irreducible multiplicities. Positive
multiplicities correspond to actual representations; negative multiplicities
arise in virtual differences.

This is distinct from the full weight-multiplicity character returned by
[`freudenthal_formula`](@ref) and the dominant-representative weight
multiplicity dictionary returned by [`dominant_character`](@ref).

# Examples
```jldoctest
julia> using Semisimple

julia> ω1 = fundamental_weight(TypeA{2}, 1);

julia> V = WeylCharacter(ω1)
A2(1, 0)

julia> V + V == 2 * V
true
```
"""
struct WeylCharacter{DT<:DynkinType,R}
  # Mapping from dominant weight → multiplicity.
  # Zero-multiplicity entries are pruned.
  terms::Dict{WeightLatticeElem{DT,R},Int}
end

# Per-rank root data reused across `dominant_character` calls.  Only the rank
# appears as a type parameter, so the Freudenthal kernel below is compiled
# once per rank and shared by all Dynkin families of that rank.
struct DominantCharacterTypeData{R}
  α_w::Vector{SVector{R,Int}}
  α_dot_α::Vector{Int}
  dα::Vector{SVector{R,Int}}
  max_level::Int
  roots_by_level::Vector{Vector{Int}}
end

# ─── Constructors ────────────────────────────────────────────────────────────

"""
    WeylCharacter(λ::WeightLatticeElem{DT,R}, m::Integer=1)

Irreducible character ``m \\cdot \\mathrm{V}(λ)``. Requires `λ` to be dominant.
"""
function WeylCharacter(λ::WeightLatticeElem{DT,R}, m::Integer=1) where {DT,R}
  is_dominant(λ) || throw(ArgumentError("Weight must be dominant"))
  d = Dict{WeightLatticeElem{DT,R},Int}()
  iszero(m) || (d[λ] = Int(m))
  return WeylCharacter{DT,R}(d)
end

"""
    WeylCharacter(::Type{DT}, v) -> WeylCharacter{DT,R}

Irreducible character ``\\mathrm{V}(λ)`` where `λ` is the dominant weight
with the given coordinates in the fundamental weight basis.

# Examples
```jldoctest
julia> using Semisimple

julia> WeylCharacter(TypeA{2}, [1, 0])
A2(1, 0)
```
"""
function WeylCharacter(::Type{DT}, v::AbstractVector{<:Integer}) where {DT<:DynkinType}
  return WeylCharacter(WeightLatticeElem(DT, v))
end

"""
    WeylCharacter(::Type{DT}) -> WeylCharacter{DT,R}

The zero virtual character (additive identity).
"""
function WeylCharacter(::Type{DT}) where {DT<:DynkinType}
  R = rank(DT)
  return WeylCharacter{DT,R}(Dict{WeightLatticeElem{DT,R},Int}())
end

# ─── Basic queries ───────────────────────────────────────────────────────────

Base.iszero(V::WeylCharacter) = isempty(V.terms)

Base.isone(V::WeylCharacter{DT,R}) where {DT,R} =
  length(V.terms) == 1 && haskey(V.terms, zero(WeightLatticeElem{DT,R})) &&
  V.terms[zero(WeightLatticeElem{DT,R})] == 1

"""
    is_effective(V::WeylCharacter) -> Bool

True when all multiplicities are non-negative, i.e. `V` corresponds to
an actual (not merely virtual) representation.

# Examples
```jldoctest
julia> using Semisimple

julia> V = WeylCharacter(fundamental_weight(TypeA{2}, 1));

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

julia> V = WeylCharacter(fundamental_weight(TypeA{2}, 1));

julia> is_irreducible(V)
true

julia> is_irreducible(2V)
false
```
"""
is_irreducible(V::WeylCharacter) =
  length(V.terms) == 1 && first(values(V.terms)) == 1

"""
    highest_weight(V::WeylCharacter{DT,R}) -> WeightLatticeElem{DT,R}

Return the highest weight of an irreducible virtual character.
Throws if `V` is not irreducible.

# Examples
```jldoctest
julia> using Semisimple

julia> V = WeylCharacter(fundamental_weight(TypeA{2}, 1));

julia> highest_weight(V)
ω1
```
"""
function highest_weight(V::WeylCharacter{DT,R}) where {DT,R}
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

julia> ω1 = fundamental_weight(TypeA{2}, 1);

julia> V = WeylCharacter(ω1);

julia> degree(V)  # dim of standard representation
3

julia> degree(V^2)  # dim of V ⊗ V = Sym²V ⊕ ⋀²V
9

julia> degree(Sym(2, V))  # dim of Sym²V
6

julia> # Virtual character: V(ω1) - V(ω2) has degree 0 (both dim 3)
       degree(V - WeylCharacter(fundamental_weight(TypeA{2}, 2)))
0

julia> ω8 = fundamental_weight(TypeE{8}, 8);

julia> degree(WeylCharacter(ω8))
248
```
"""
function degree(V::WeylCharacter{DT,R}) where {DT,R}
  result = BigInt(0)
  for (λ, m) in V.terms
    result += m * degree(λ)
  end
  return result
end

# ─── Iteration & collection ─────────────────────────────────────────────────

Base.iterate(V::WeylCharacter, args...) = iterate(V.terms, args...)
Base.length(V::WeylCharacter) = length(V.terms)
Base.pairs(V::WeylCharacter) = pairs(V.terms)
Base.keys(V::WeylCharacter) = keys(V.terms)
Base.values(V::WeylCharacter) = values(V.terms)

# ─── Display ─────────────────────────────────────────────────────────────────

function Base.show(io::IO, V::WeylCharacter{DT,R}) where {DT,R}
  if isempty(V.terms)
    print(io, "0")
    return nothing
  end
  type_str = _type_name(DT)
  first_term = true
  # Sort by weight for deterministic display
  for (w, m) in sort!(collect(V.terms); by=p -> p.first.vec, rev=true)
    wstr = "(" * join(w.vec, ", ") * ")"
    if first_term
      if m == 1
        print(io, type_str, wstr)
      elseif m == -1
        print(io, "-", type_str, wstr)
      else
        print(io, m, "*", type_str, wstr)
      end
      first_term = false
    else
      if m == 1
        print(io, " + ", type_str, wstr)
      elseif m == -1
        print(io, " - ", type_str, wstr)
      elseif m > 0
        print(io, " + ", m, "*", type_str, wstr)
      else  # m < 0, m ≠ -1
        print(io, " - ", -m, "*", type_str, wstr)
      end
    end
  end
end

# ─── Arithmetic ──────────────────────────────────────────────────────────────

function Base.:+(V::WeylCharacter{DT,R}, W::WeylCharacter{DT,R}) where {DT,R}
  result = copy(V.terms)
  for (λ, m) in W.terms
    new_m = get(result, λ, 0) + m
    if iszero(new_m)
      delete!(result, λ)
    else
      result[λ] = new_m
    end
  end
  return WeylCharacter{DT,R}(result)
end

function Base.:-(V::WeylCharacter{DT,R}, W::WeylCharacter{DT,R}) where {DT,R}
  result = copy(V.terms)
  for (λ, m) in W.terms
    new_m = get(result, λ, 0) - m
    if iszero(new_m)
      delete!(result, λ)
    else
      result[λ] = new_m
    end
  end
  return WeylCharacter{DT,R}(result)
end

Base.:-(V::WeylCharacter{DT,R}) where {DT,R} = WeylCharacter{DT,R}(
  Dict(λ => -m for (λ, m) in V.terms)
)

function Base.:*(a::Integer, V::WeylCharacter{DT,R}) where {DT,R}
  iszero(a) && return WeylCharacter(DT)
  return WeylCharacter{DT,R}(Dict(λ => a * m for (λ, m) in V.terms))
end

Base.:*(V::WeylCharacter, a::Integer) = a * V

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

julia> ω1 = fundamental_weight(TypeA{2}, 1);

julia> V = WeylCharacter(ω1);

julia> V^2 == tensor_product(ω1, ω1)
true

julia> V^0 == WeylCharacter(zero(ω1))
true
```
"""
function Base.:^(V::WeylCharacter{DT,R}, n::Integer) where {DT,R}
  n < 0 && throw(ArgumentError("WeylCharacter power requires n ≥ 0"))
  n == 0 && return WeylCharacter(WeightLatticeElem{DT,R}(zero(SVector{R,Int})))
  n == 1 && return V
  # Right-to-left sequential multiplication: V * (V * (V * ⋯))
  # This is more efficient for Brauer–Klimyk than repeated squaring,
  # because each intermediate product is tensored with the small factor V.
  result = V
  for _ in 2:n
    result = V * result
  end
  return result
end

Base.:(==)(V::WeylCharacter{DT,R}, W::WeylCharacter{DT,R}) where {DT,R} =
  V.terms == W.terms

Base.hash(V::WeylCharacter, h::UInt) = hash(V.terms, h)

"""
    add!(V::WeylCharacter{DT,R}, W::WeylCharacter{DT,R}) -> WeylCharacter{DT,R}

Add `W` into `V` in-place, modifying `V`. Returns `V`.

# Examples
```jldoctest
julia> using Semisimple

julia> ω1 = fundamental_weight(TypeA{2}, 1);

julia> V = WeylCharacter(ω1); W = WeylCharacter(ω1);

julia> add!(V, W) == 2 * WeylCharacter(ω1)
true
```
"""
function add!(V::WeylCharacter{DT,R}, W::WeylCharacter{DT,R}) where {DT,R}
  for (λ, m) in W.terms
    new_m = get(V.terms, λ, 0) + m
    if iszero(new_m)
      delete!(V.terms, λ)
    else
      V.terms[λ] = new_m
    end
  end
  return V
end

"""
    addmul!(V::WeylCharacter{DT,R}, W::WeylCharacter{DT,R}, c::Integer) -> WeylCharacter{DT,R}

Add `c * W` into `V` in-place, modifying `V`. Returns `V`.

# Examples
```jldoctest
julia> using Semisimple

julia> ω1 = fundamental_weight(TypeA{2}, 1);

julia> V = WeylCharacter(TypeA{2}); W = WeylCharacter(ω1);

julia> addmul!(V, W, 3) == 3 * WeylCharacter(ω1)
true
```
"""
function addmul!(V::WeylCharacter{DT,R}, W::WeylCharacter{DT,R}, c::Integer) where {DT,R}
  iszero(c) && return V
  for (λ, m) in W.terms
    new_m = get(V.terms, λ, 0) + c * m
    if iszero(new_m)
      delete!(V.terms, λ)
    else
      V.terms[λ] = new_m
    end
  end
  return V
end

# ─── Tensor product (multiplication in the representation ring) ──────────────

"""
    *(V::WeylCharacter, W::WeylCharacter) -> WeylCharacter

Tensor product of virtual characters, computed via Brauer–Klimyk.
Equivalent to the ring multiplication in the representation ring.
"""
function Base.:*(V::WeylCharacter{DT,R}, W::WeylCharacter{DT,R}) where {DT,R}
  return tensor_product(V, W)
end

"""
    tensor_product(V::WeylCharacter{DT,R}, W::WeylCharacter{DT,R}) -> WeylCharacter{DT,R}

Tensor product decomposition of two virtual characters.
Iterates over all pairs `(λ, m)` in `V` and `(μ, n)` in `W`, computes
`tensor_product(λ, μ)` via Brauer–Klimyk, and accumulates `m * n * result`.

# Examples
```jldoctest
julia> using Semisimple

julia> ω1 = fundamental_weight(TypeA{2}, 1);

julia> V = WeylCharacter(ω1);

julia> V * V == Sym(2, V) + ⋀(2, V)
true

julia> V^3  # right-to-left tensor power
A2(3, 0) + 2*A2(1, 1) + A2(0, 0)
```
"""
function tensor_product(V::WeylCharacter{DT,R}, W::WeylCharacter{DT,R}) where {DT,R}
  # Swap so the character with fewer terms is the outer loop (decomposed
  # via Freudenthal). This mirrors SageMath's product_on_basis optimization.
  if length(V.terms) > length(W.terms)
    V, W = W, V
  end
  result = WeylCharacter(DT)
  for (λ, m) in V.terms
    for (μ, n) in W.terms
      t = tensor_product(λ, μ)
      addmul!(result, t, m * n)
    end
  end
  return result
end

# ═══════════════════════════════════════════════════════════════════════════════
#  Freudenthal's recursion formula — weight multiplicities
# ═══════════════════════════════════════════════════════════════════════════════

"""
    freudenthal_formula(λ::WeightLatticeElem{DT,R}) -> Dict{SVector{R,Int}, BigInt}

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

julia> ω1 = fundamental_weight(TypeA{2}, 1);

julia> mults = freudenthal_formula(ω1);

julia> mults[[1, 0]]
1

julia> sum(values(mults))  # = dim V(ω1) = 3
3

julia> ω2 = fundamental_weight(TypeA{2}, 2);

julia> mults = freudenthal_formula(ω1 + ω2);  # adjoint of A2

julia> length(mults)  # 7 distinct weights
7

julia> sum(values(mults))  # dim = 8
8
```
"""
function freudenthal_formula(λ::WeightLatticeElem{DT,R}) where {DT,R}
  return _expand_dominant_orbits(DT, dominant_character(λ), 1)
end

"""
    _expand_dominant_orbits(::Type{DT}, dom_mults, k) -> Dict{SVector{R,Int}, BigInt}

Expand a dominant-only multiplicity dictionary to the full weight system,
scaling every weight by `k` (`k = 1` for the plain character, `k > 1` for the
`k`-th Adams operator).  Uses [`weylloop`](@ref) directly to avoid
materialising intermediate orbit vectors.  Shared by
[`freudenthal_formula`](@ref) and [`adams_operator`](@ref) so that only one
orbit-expansion closure is compiled per Dynkin type.
"""
function _expand_dominant_orbits(
  ::Type{DT}, dom_mults::Dict{SVector{R,Int},BigInt}, k::Integer
) where {DT,R}
  scale = Int(k)
  v_buf = Vector{Int}(undef, R)
  multiplicities = Dict{SVector{R,Int},BigInt}()
  for (μ_vec, m) in dom_mults
    iszero(m) && continue
    for i in 1:R
      v_buf[i] = μ_vec[i]
    end
    weylloop(DT, v_buf) do tmp
      multiplicities[SVector{R,Int}(ntuple(i -> scale * tmp[i], Val(R)))] = m
    end
  end

  return multiplicities
end

# Rank-level builder for the per-type root data, compiled once per rank.
Base.@constprop :none function _build_dominant_character_type_data(
  pos_roots::Vector{SVector{R,Int}}, C::SMatrix{R,R,Int}, B::SMatrix{R,R,Int},
  d::SVector{R,Int},
) where {R}
  n_pos = length(pos_roots)

  α_w = [
    SVector{R,Int}(ntuple(j -> sum(C[j, i] * α_root[i] for i in 1:R), R)) for
    α_root in pos_roots
  ]

  α_dot_α = [
    begin
      s = 0
      for j in 1:R, i in 1:R
        s += v[i] * B[i, j] * v[j]
      end
      s
    end for v in pos_roots
  ]

  dα = [SVector{R,Int}(ntuple(i -> d[i] * v[i], R)) for v in pos_roots]

  max_level = sum(pos_roots[end])
  rbl = [Int[] for _ in 1:max_level]
  for k in 1:n_pos
    lev = sum(pos_roots[k])
    push!(rbl[lev], k)
  end

  return DominantCharacterTypeData{R}(α_w, α_dot_α, dα, max_level, rbl)
end

function _dominant_character_type_data(::Type{DT}) where {DT<:DynkinType}
  R = rank(DT)
  lock(_dominant_character_type_lock)
  try
    cached = _typedict_get(_dominant_character_type_cache, DT)
    cached === nothing || return cached::DominantCharacterTypeData{R}
    # These arrays depend only on the root system type, not on the highest weight.
    # Caching them avoids rebuilding the same root-coordinate transforms for every
    # dominant_character call and benefits all downstream algorithms that rely on it.
    RS = RootSystem(DT)
    data = _build_dominant_character_type_data(
      RS.positive_roots_list,
      cartan_matrix(DT),
      cartan_bilinear_form(DT),
      cartan_symmetrizer(DT),
    )
    _typedict_set!(_dominant_character_type_cache, DT, data)
    return data
  finally
    unlock(_dominant_character_type_lock)
  end
end

"""
    dominant_character(λ::WeightLatticeElem{DT,R}) -> Dict{SVector{R,Int}, BigInt}

Compute the **dominant character** of the irreducible representation
``\\mathrm{V}(λ)`` using Freudenthal's recursion.

The result records the weight multiplicity on the unique dominant representative
of each Weyl orbit of weights in ``\\mathrm{V}(λ)``. It is a compact form of the
full weight character, not an irreducible decomposition.

This function computes the dominant character using Freudenthal's recursion formula
and returns a `Dict{SVector{R,Int}, BigInt}` with dominant weight coordinates as
keys and multiplicities as values. Multiplicities are stored as `BigInt` because
the Freudenthal recursion accumulates intermediates that exceed `typemax(Int64)`
for large representations such as ``\\mathrm{V}(ρ)`` of E₈.

Results are cached per highest weight; clear with [`clear_all_caches!`](@ref).

**Expanding the dominant character:**
- Use [`freudenthal_formula`](@ref) to expand the dominant character into
  the full character polynomial (all W-orbit members listed with their multiplicities).
- Use [`weight_multiplicity`](@ref) to query the multiplicity of a single weight without
  computing the entire W-orbit.

# Examples
```jldoctest
julia> using Semisimple

julia> ω1 = fundamental_weight(TypeA{2}, 1);

julia> dc = dominant_character(ω1);

julia> length(dc)   # V(ω1) of A2 has 1 dominant weight
1

julia> dc[[1, 0]]   # multiplicity of ω1 itself
1

julia> adj = ω1 + fundamental_weight(TypeA{2}, 2);

julia> dc_adj = dominant_character(adj);

julia> dc_adj[[0, 0]]   # zero weight multiplicity in adjoint
2
```
"""
function dominant_character(λ::WeightLatticeElem{DT,R}) where {DT,R}
  is_dominant(λ) || throw(ArgumentError("Weight must be dominant"))

  # Check cache first (coordinate-vector key: see note on the cache accessors)
  cache_key = (DT, λ.vec)
  cached = _get_dominant_cache(DT, cache_key)
  cached !== nothing && return cached

  RS = RootSystem(DT)
  S, B_omega_S = omega_bilinear_form_scaled(DT)
  dom_result = _dominant_character_kernel(
    λ.vec,
    cartan_matrix(DT),
    cartan_matrix_inverse(DT),
    RS.positive_roots_list,
    RS.refl,
    _dominant_character_type_data(DT),
    S,
    B_omega_S,
    _type_name(DT),
  )

  _set_dominant_cache!(cache_key, dom_result)
  return dom_result
end

# Rank-level Freudenthal kernel: all arguments are typed by the rank R only,
# so this (the most expensive method in the package to compile) is compiled
# once per rank and shared by every Dynkin family of that rank.
# `@constprop :none` keeps inference from re-specializing the body on each
# caller's compile-time-constant Cartan data, which would reintroduce the
# per-Dynkin-type compilation cost.
Base.@constprop :none function _dominant_character_kernel(
  λ_vec::SVector{R,Int},
  C::SMatrix{R,R,Int},
  Cinv::SMatrix{R,R,Rational{Int}},
  pos_roots::Vector{SVector{R,Int}},
  refl::Matrix{UInt},
  type_data::DominantCharacterTypeData{R},
  S::Int,
  B_omega_S::SMatrix{R,R,Int},
  type_name::String,
) where {R}
  # ─── Phase 1: compute dominant weights below λ ─────────────────────
  dom_weights = _dominant_weights_kernel(λ_vec, C, Cinv, pos_roots)

  # Build dominant-weight → index map for fast lookup
  n_dom = length(dom_weights)
  dom_index = Dict{SVector{R,Int},Int}()
  sizehint!(dom_index, n_dom)
  for i in 1:n_dom
    dom_index[dom_weights[i]] = i
  end

  # Dominant multiplicities array (indexed by dom_index).
  # BigInt is required because the Freudenthal inner sum Σ and the
  # resulting multiplicities can exceed typemax(Int64) for large
  # representations (e.g. V(ρ) of E₈).
  dom_mults = [BigInt(0) for _ in 1:n_dom]
  dom_mults[1] = BigInt(1)  # m(λ) = 1

  # ─── Precompute root data ──────────────────────────────────────────
  n_pos = length(pos_roots)
  α_w = type_data.α_w
  α_dot_α = type_data.α_dot_α
  dα = type_data.dα

  ρ_vec = SVector{R,Int}(ntuple(_ -> 1, Val(R)))

  # ─── Precompute ‖μ+ρ‖² for each dominant weight ───────────────────
  λρ_vec = λ_vec + ρ_vec
  first_term_S = 0
  for j in 1:R, i in 1:R
    first_term_S += λρ_vec[i] * B_omega_S[i, j] * λρ_vec[j]
  end

  # Workspace for conjugate_dominant_weight (reusable MVector)
  v_work = MVector{R,Int}(undef)

  # Pre-allocate root_mults workspace (reused across iterations)
  root_mults = Vector{Int}(undef, n_pos)

  # ─── Phase 2: Freudenthal recursion over dominant weights ──────────
  # dom_weights is sorted by decreasing height, so index 1 = λ.
  # We process indices 2..n_dom (each weight is below λ).
  for idx in 2:n_dom
    μ_vec = dom_weights[idx]
    Σ = BigInt(0)

    # ── gather_roots: merge W_μ-equivalent roots ──────────────────────
    # When μ_j == 0, the simple reflection s_j stabilises μ.
    # Roots in the same W_μ-orbit give identical contributions.
    # Process roots by increasing level (height) so transfers always go
    # to higher levels and are never revisited (matching LiE's algorithm).
    fill!(root_mults, 1)
    has_zero = false
    for j in 1:R
      if μ_vec[j] == 0
        has_zero = true
        break
      end
    end
    if has_zero
      # Group roots by level (height = sum of root coords)
      max_level = type_data.max_level
      rbl = type_data.roots_by_level
      for lev in 1:max_level
        for j in 1:R
          μ_vec[j] == 0 || continue
          for k in rbl[lev]
            root_mults[k] == 0 && continue
            e = -α_w[k][j]
            if e > 0
              target = refl[j, k]
              if target != 0
                root_mults[target] += root_mults[k]
                root_mults[k] = 0
              end
            end
          end
        end
      end
    end

    # ── Inner Freudenthal sum ─────────────────────────────────────────
    for k in 1:n_pos
      root_mults[k] == 0 && continue

      # (μ, α_k) = Σ μ_i * d_i * α_root_i
      μ_dot_α = 0
      @inbounds for i in 1:R
        μ_dot_α += μ_vec[i] * dα[k][i]
      end

      ν_vec = μ_vec + α_w[k]
      n = 1
      while true
        # Fold ν to dominant chamber
        @inbounds for i in 1:R
          v_work[i] = ν_vec[i]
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
        ν_dom = SVector{R,Int}(v_work)

        # Look up in dominant weight table
        di = get(dom_index, ν_dom, 0)
        if di == 0
          break  # left the weight system
        end

        if dom_mults[di] != 0
          ip = μ_dot_α + n * α_dot_α[k]
          Σ += root_mults[k] * dom_mults[di] * ip
        end

        ν_vec = ν_vec + α_w[k]
        n += 1
      end
    end

    if !iszero(Σ)
      μρ_vec = μ_vec + ρ_vec
      second_term_S = 0
      @inbounds for j in 1:R, i in 1:R
        second_term_S += μρ_vec[i] * B_omega_S[i, j] * μρ_vec[j]
      end

      denom_S = first_term_S - second_term_S
      iszero(denom_S) && throw(
        DomainError(
          μ_vec,
          "Freudenthal formula for type $type_name and highest weight $λ_vec has zero denominator at μ=$μ_vec",
        ),
      )

      numerator = 2 * S * Σ
      mult, rem = divrem(numerator, denom_S)
      iszero(rem) || throw(
        DomainError(
          (numerator=numerator, denominator=denom_S),
          "Freudenthal formula for type $type_name and highest weight $λ_vec gave a non-integer multiplicity at μ=$μ_vec: $numerator / $denom_S",
        ),
      )
      dom_mults[idx] = mult
    end
  end

  # ─── Build dominant-only result dict ─────────────────────────────
  dom_result = Dict{SVector{R,Int},BigInt}()
  sizehint!(dom_result, n_dom)
  for idx in 1:n_dom
    iszero(dom_mults[idx]) && continue
    dom_result[dom_weights[idx]] = dom_mults[idx]
  end

  return dom_result
end

"""
    weight_multiplicity(λ::WeightLatticeElem{DT,R}, μ::WeightLatticeElem{DT,R}) -> BigInt

Return the multiplicity of weight `μ` in the irreducible representation
``\\mathrm{V}(λ)``.  This is a convenience wrapper around
[`freudenthal_formula`](@ref). The return type is `BigInt` because
multiplicities in large representations (e.g. ``\\mathrm{V}(ρ)`` of E₈) can
exceed `typemax(Int64)`.

# Examples
```jldoctest
julia> using Semisimple

julia> ω1 = fundamental_weight(TypeA{2}, 1); ω2 = fundamental_weight(TypeA{2}, 2);

julia> weight_multiplicity(ω1 + ω2, zero(ω1))   # zero weight of adjoint
2
```
"""
function weight_multiplicity(
  λ::WeightLatticeElem{DT,R}, μ::WeightLatticeElem{DT,R}
) where {DT,R}
  # All weights in the same Weyl orbit have the same multiplicity,
  # so we can look up the dominant conjugate in the dominant character.
  dom_mults = dominant_character(λ)
  μ_dom = conjugate_dominant_weight(μ)
  return get(dom_mults, μ_dom.vec, BigInt(0))
end

# ═══════════════════════════════════════════════════════════════════════════════
#  dot-reduce — Weyl group orbit reduction with sign
# ═══════════════════════════════════════════════════════════════════════════════

"""
    dot_reduce(λ::WeightLatticeElem{DT,R}) -> Tuple{Int, WeightLatticeElem{DT,R}}

Compute the "dot-action reduction" of `λ`:

Return `(ε, μ)` where:
- `μ` is the dominant weight such that `w ⋅ λ = μ` under the dot action
  `w ⋅ λ = w(λ + ρ) - ρ` for some Weyl group element `w`
- `ε = (-1)^{ℓ(w)}` is the sign of `w`, or `ε = 0` if `λ + ρ` is singular
  (lies on a Weyl chamber wall)

This is the key ingredient in the Brauer–Klimyk algorithm.
"""
function dot_reduce(λ::WeightLatticeElem{DT,R}) where {DT,R}
  v = MVector{R,Int}(λ.vec)
  ε = _dot_reduce_fold!(v, cartan_matrix(DT))
  ε == 0 && return (0, WeightLatticeElem{DT,R}(zero(SVector{R,Int})))
  return (ε, WeightLatticeElem{DT,R}(SVector{R,Int}(v)))
end

# Core of `dot_reduce`: folds `v` to the dominant chamber under the dot action
# in place and returns the sign `ε` (or 0 when `λ + ρ` is singular).  `@inline`
# so each caller const-folds its constant Cartan matrix into the loop.
@inline function _dot_reduce_fold!(
  v::MVector{R,Int}, C::SMatrix{R,R,Int}
) where {R}
  ε = 1

  # Iteratively reflect until dominant.
  # The "dot action" s_i · λ = s_i(λ + ρ) − ρ
  # In ω-coordinates: (λ + ρ)_i = λ_i + 1. The weight λ + ρ is regular
  # dominant iff all (λ_i + 1) > 0, i.e. λ_i ≥ 0 iff λ_i + 1 ≥ 1.
  # The dot-action reflection by s_i acts on (λ+ρ) as ordinary reflection,
  # then subtracts ρ. So the coefficient of ωᵢ in the dot action is:
  # new_λ_i = -1 - λ_i  if reflecting only node i with pairing λ_i + 1.
  #
  # More precisely: s_i · λ = s_i(λ + ρ) - ρ.
  # s_i(λ + ρ)_j = (λ + ρ)_j - (λ + ρ)_i * C[j,i]
  # So (s_i · λ)_j = (λ + ρ)_j - (λ + ρ)_i * C[j,i] - 1
  #                = λ_j + 1 - (λ_i + 1) * C[j,i] - 1
  #                = λ_j - (λ_i + 1) * C[j,i]
  #
  # In particular, (s_i · λ)_i = λ_i - (λ_i + 1) * 2 = -λ_i - 2

  while true
    done = true
    for s in 1:R
      c = v[s]  # = λ_s coordinate

      # (λ + ρ)_s = c + 1
      # If c + 1 == 0, i.e. c == -1, then λ+ρ is on the wall → singular
      c == -1 && return 0

      # If c + 1 < 0 (i.e. c ≤ -2), reflect
      if c <= -2
        ε = -ε
        pairing = c + 1  # = (λ+ρ)_s
        for j in 1:R
          v[j] -= pairing * C[j, s]
        end
        # After reflection: v[s] = c - pairing * 2 = c - (c+1)*2 = -c - 2
        done = false
        break
      end
    end
    done && break
  end

  return ε
end

# ═══════════════════════════════════════════════════════════════════════════════
#  Brauer–Klimyk algorithm — tensor product with an irreducible
# ═══════════════════════════════════════════════════════════════════════════════

"""
    brauer_klimyk(char::Dict{SVector{R,Int}, <:Integer}, μ::WeightLatticeElem{DT,R}) -> WeylCharacter{DT,R}

Tensor the representation with weight multiplicities `char` (as from
[`freudenthal_formula`](@ref)) with the irreducible representation ``\\mathrm{V}(μ)``,
using the Brauer–Klimyk formula:

``\\mathrm{V} \\otimes \\mathrm{V}(μ) = \\sum_{\\text{weights } λ \\text{ of } \\mathrm{V}} m(λ) \\cdot ε(λ+μ) \\cdot \\mathrm{V}(ν(λ+μ))``

where `(ε, ν) = dot_reduce(μ + λ)`. Accepts `BigInt`-valued multiplicities (as
returned by [`freudenthal_formula`](@ref)); the resulting irreducible
multiplicities are stored as `Int` in the returned `WeylCharacter`, so this will
throw `InexactError` if any of them exceeds `typemax(Int64)`.
"""
function brauer_klimyk(
  char::Dict{SVector{R,Int},<:Integer}, μ::WeightLatticeElem{DT,R}
) where {DT,R}
  is_dominant(μ) || throw(ArgumentError("Weight μ must be dominant"))

  # Accumulate in BigInt so this works regardless of whether `char` carries
  # `Int` or `BigInt` multiplicities (Freudenthal now returns `BigInt`).
  acc = Dict{WeightLatticeElem{DT,R},BigInt}()

  for (λ_vec, m) in char
    λ_wt = WeightLatticeElem{DT,R}(λ_vec)
    (ε, ν) = dot_reduce(μ + λ_wt)

    if ε == 1
      acc[ν] = get(acc, ν, BigInt(0)) + m
    elseif ε == -1
      acc[ν] = get(acc, ν, BigInt(0)) - m
    end
    # ε == 0: singular, skip
  end

  result = Dict{WeightLatticeElem{DT,R},Int}()
  for (k, v) in acc
    iszero(v) && continue
    result[k] = Int(v)
  end
  return WeylCharacter{DT,R}(result)
end

"""
    _brauer_klimyk_dominant(dom_char::Dict{SVector{R,Int}, <:Integer}, μ::WeightLatticeElem{DT,R}) -> WeylCharacter{DT,R}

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
  dom_char::Dict{SVector{R,Int},<:Integer}, μ::WeightLatticeElem{DT,R}
) where {DT,R}
  is_dominant(μ) || throw(ArgumentError("Weight μ must be dominant"))

  C = cartan_matrix(DT)
  # Accumulate in BigInt: dom_char may now carry BigInt multiplicities, and
  # the orbit-sum can also exceed Int range. Final per-irreducible totals are
  # narrowed to Int when wrapped in WeylCharacter below.
  #
  # The accumulator is keyed by coordinate vectors (not WeightLatticeElem), so
  # the orbit-traversal closure below captures only rank-typed state and the
  # weylloop instantiation is shared by all Dynkin types of rank R.
  acc = Dict{SVector{R,Int},BigInt}()
  dr = MVector{R,Int}(undef)      # workspace for dot_reduce
  v_buf = Vector{Int}(undef, R)   # reusable buffer for weylloop input
  μ_vec = μ.vec

  for (λ_dom_vec, m) in dom_char
    iszero(m) && continue

    # Traverse the Weyl orbit of λ_dom, applying dot_reduce(μ + w) inline.
    copyto!(v_buf, λ_dom_vec)
    weylloop(DT, v_buf) do orbit_wt
      # Inline dot_reduce(μ + orbit_wt)
      for j in 1:R
        dr[j] = μ_vec[j] + orbit_wt[j]
      end

      ε = 1
      while true
        done = true
        for s in 1:R
          c = dr[s]
          if c == -1
            ε = 0
            done = true
            break
          end
          if c <= -2
            ε = -ε
            pairing = c + 1
            for j in 1:R
              dr[j] -= pairing * C[j, s]
            end
            done = false
            break
          end
        end
        done && break
      end

      if ε != 0
        ν = SVector{R,Int}(dr)
        acc[ν] = get(acc, ν, BigInt(0)) + ε * m
      end
    end
  end

  result = Dict{WeightLatticeElem{DT,R},Int}()
  for (k, v) in acc
    iszero(v) && continue
    result[WeightLatticeElem{DT,R}(k)] = Int(v)
  end
  return WeylCharacter{DT,R}(result)
end

# ═══════════════════════════════════════════════════════════════════════════════
#  Littlewood–Richardson rule — tensor products in Type A
# ═══════════════════════════════════════════════════════════════════════════════

"""
    _weight_to_partition(λ::WeightLatticeElem{TypeA{N},N}) -> Vector{Int}

Convert a dominant weight in fundamental weight coordinates to a partition
with ``N+1`` parts (for ``\\mathrm{GL}_{N+1}``).

For ``\\mathrm{A}_N``, the dominant weight ``λ = (λ_1, …, λ_N)`` in the
fundamental weight basis corresponds to the partition
``μ = (μ_1 ≥ μ_2 ≥ ⋯ ≥ μ_N ≥ 0)`` where ``μ_i = λ_i + λ_{i+1} + ⋯ + λ_N``
(partial sums from right to left), with ``μ_{N+1} = 0``.
"""
function _weight_to_partition(λ::WeightLatticeElem{TypeA{N},N}) where {N}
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
    _partition_to_weight(::Type{TypeA{N}}, p::Vector{Int}) -> WeightLatticeElem{TypeA{N},N}

Convert a partition back to a dominant weight in the fundamental weight basis
for ``\\mathrm{SL}_{N+1}``. First reduces the partition by subtracting the
minimum part (to pass from ``\\mathrm{GL}`` to ``\\mathrm{SL}``), then computes
successive differences: ``λ_i = μ_i - μ_{i+1}``.
"""
function _partition_to_weight(::Type{TypeA{N}}, p::Vector{<:Integer}) where {N}
  # Reduce: subtract the minimum part (SL quotient)
  m = length(p) >= N + 1 ? p[N + 1] : 0
  v = SVector{N,Int}(
    ntuple(N) do i
      pi = i <= length(p) ? p[i] - m : 0
      pi_next = i + 1 <= length(p) ? p[i + 1] - m : 0
      pi - pi_next
    end,
  )
  return WeightLatticeElem{TypeA{N},N}(v)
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
    lr_tensor_product(λ::WeightLatticeElem{TypeA{N},N}, μ::WeightLatticeElem{TypeA{N},N}) -> WeylCharacter{TypeA{N},N}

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

julia> ω1 = fundamental_weight(TypeA{2}, 1); ω2 = fundamental_weight(TypeA{2}, 2);

julia> lr_tensor_product(ω1, ω1)
A2(2, 0) + A2(0, 1)

julia> lr_tensor_product(ω1, ω2)
A2(1, 1) + A2(0, 0)

julia> lr_tensor_product(ω1 + ω2, ω1)  # 8 ⊗ 3 in A2
A2(2, 1) + A2(1, 0) + A2(0, 2)
```
"""
function lr_tensor_product(
  λ::WeightLatticeElem{TypeA{N},N}, μ::WeightLatticeElem{TypeA{N},N}
) where {N}
  is_dominant(λ) || throw(ArgumentError("First weight must be dominant"))
  is_dominant(μ) || throw(ArgumentError("Second weight must be dominant"))

  α = _weight_to_partition(λ)
  β = _weight_to_partition(μ)

  # Use N+1 parts for GL(N+1) → SL(N+1) reduction
  coeffs = _lr_coefficients(α, β, N + 1)

  result = Dict{WeightLatticeElem{TypeA{N},N},Int}()
  for (ν, c) in coeffs
    w = _partition_to_weight(TypeA{N}, ν)
    result[w] = get(result, w, 0) + c
  end

  filter!(p -> !iszero(p.second), result)
  return WeylCharacter{TypeA{N},N}(result)
end

export lr_tensor_product

# ═══════════════════════════════════════════════════════════════════════════════
#  Tensor product — irreducible ⊗ irreducible
# ═══════════════════════════════════════════════════════════════════════════════

# Module-private LRU caches. Keep cache traffic centralized in the typed
# `_get_*_cache` / `_set_*_cache!` helpers so callers do not reach into
# `Any`-typed storage directly.
# Key: (DT, λ, μ), Value: WeylCharacter. Uses canonical key ordering.
const _tensor_cache = let b = _default_cache_budget()
  LRU{Tuple{Type,Any,Any},Any}(;
    maxsize=_cache_maxsize(b, _DEFAULT_TENSOR_FRAC),
    by=Base.summarysize,
  )
end

# Cache for dominant character computations (Freudenthal recursion).
# Key: (DT, λ), Value: Dict{SVector{R,Int}, BigInt} (dominant weights → multiplicities).
const _dominant_character_cache = let b = _default_cache_budget()
  LRU{Tuple{Type,Any},Any}(;
    maxsize=_cache_maxsize(b, _DEFAULT_DOMINANT_FRAC),
    by=Base.summarysize,
  )
end

# Cache for type-only Freudenthal data reused across dominant_character calls.
const _dominant_character_type_cache = Dict{Type,Any}()
const _dominant_character_type_lock = ReentrantLock()

"""
    tensor_product(λ::WeightLatticeElem{DT,R}, μ::WeightLatticeElem{DT,R}) -> WeylCharacter{DT,R}

Decompose the tensor product ``\\mathrm{V}(λ) \\otimes \\mathrm{V}(μ)`` into irreducibles using the
Brauer–Klimyk algorithm. The Freudenthal formula is applied to whichever
factor has smaller dimension, for efficiency.

# Examples
```jldoctest
julia> using Semisimple

julia> ω1 = fundamental_weight(TypeA{2}, 1); ω2 = fundamental_weight(TypeA{2}, 2);

julia> tensor_product(ω1, ω1)
A2(2, 0) + A2(0, 1)

julia> ω1 = fundamental_weight(TypeA{3}, 1); tensor_product(ω1, ω1)
A3(2, 0, 0) + A3(0, 1, 0)
```
"""
function tensor_product(λ::WeightLatticeElem{DT,R}, μ::WeightLatticeElem{DT,R}) where {DT,R}
  is_dominant(λ) || throw(ArgumentError("First weight must be dominant"))
  is_dominant(μ) || throw(ArgumentError("Second weight must be dominant"))

  # Canonical key: lexicographically smaller weight first (avoids double lookup)
  a, b = λ.vec <= μ.vec ? (λ, μ) : (μ, λ)
  key = (DT, a.vec, b.vec)
  cached = _get_tensor_cache(DT, key)
  cached !== nothing && return cached

  if DT <: ProductDynkinType
    result = _tensor_product_factorwise(λ, μ)
    _set_tensor_cache!(key, result)
    return result
  end

  # Brauer–Klimyk: decompose the smaller rep via Freudenthal (dominant only),
  # then expand orbits on-the-fly in BK. This avoids materializing the
  # full weight system (e.g. 5M weights for E₈).
  if degree(λ) <= degree(μ)
    result = _brauer_klimyk_dominant(dominant_character(λ), μ)
  else
    result = _brauer_klimyk_dominant(dominant_character(μ), λ)
  end

  _set_tensor_cache!(key, result)
  return result
end

# An irreducible representation of a product is an external tensor product, so
# its tensor products are determined by those for the factors.
function _tensor_product_factorwise(
  λ::WeightLatticeElem{DT,R}, μ::WeightLatticeElem{DT,R}
) where {DT<:ProductDynkinType,R}
  terms = _factorwise_terms(DT, Vector{Int}(λ.vec), Vector{Int}(μ.vec))
  result = Dict{WeightLatticeElem{DT,R},Int}()
  for (ν, m) in terms
    result[WeightLatticeElem{DT,R}(SVector{R,Int}(ν))] = m
  end
  return WeylCharacter{DT,R}(result)
end

# Compiled once, and not for every product type.
function _factorwise_terms(@nospecialize(DT::Type), a::Vector{Int}, b::Vector{Int})
  terms = [Int[] => 1]
  offset = 0
  for F in DT.parameters[1].parameters
    range = (offset + 1):(offset + rank(F)::Int)
    factor = _coordinate_terms(F, a[range], b[range])::Vector{Pair{Vector{Int},Int}}
    terms = [
      vcat(ν, κ) => Base.checked_mul(m, n) for (ν, m) in terms for (κ, n) in factor
    ]
    offset = last(range)
  end
  return terms
end

function _coordinate_terms(::Type{F}, a::Vector{Int}, b::Vector{Int}) where {F}
  V = tensor_product(WeightLatticeElem(F, a), WeightLatticeElem(F, b))
  terms = Pair{Vector{Int},Int}[]
  for (λ, m) in V.terms
    push!(terms, Vector{Int}(λ.vec) => m)
  end
  return terms
end

"""
    tensor_product(λ::WeightLatticeElem{TypeA{N},N}, μ::WeightLatticeElem{TypeA{N},N}) -> WeylCharacter{TypeA{N},N}

Specialization for type ``\\mathrm{A}``: uses the Littlewood–Richardson rule
instead of Brauer–Klimyk, which is typically much faster.
"""
function tensor_product(
  λ::WeightLatticeElem{TypeA{N},N}, μ::WeightLatticeElem{TypeA{N},N}
) where {N}
  is_dominant(λ) || throw(ArgumentError("First weight must be dominant"))
  is_dominant(μ) || throw(ArgumentError("Second weight must be dominant"))

  # Canonical key: lexicographically smaller weight first
  a, b = λ.vec <= μ.vec ? (λ, μ) : (μ, λ)
  key = (TypeA{N}, a.vec, b.vec)
  cached = _get_tensor_cache(TypeA{N}, key)
  cached !== nothing && return cached

  result = lr_tensor_product(λ, μ)

  _set_tensor_cache!(key, result)
  return result
end

# ═══════════════════════════════════════════════════════════════════════════════
#  Dual representation
# ═══════════════════════════════════════════════════════════════════════════════

"""
    dual(λ::WeightLatticeElem{DT,R}) -> WeightLatticeElem{DT,R}

Highest weight of the contragredient (dual) representation: `λ* = -w₀(λ)`.

# Examples
```jldoctest
julia> using Semisimple

julia> ω1 = fundamental_weight(TypeA{2}, 1); ω2 = fundamental_weight(TypeA{2}, 2);

julia> dual(ω1) == ω2
true

julia> [dual(fundamental_weight(TypeA{3}, i)) for i in 1:3]
3-element Vector{WeightLatticeElem{TypeA{3}, 3}}:
 ω3
 ω2
 ω1
```
"""
function dual(λ::WeightLatticeElem{DT,R}) where {DT,R}
  W = weyl_group(DT)
  w₀ = longest_element(W)
  return -(λ * w₀)
end

"""
    dual(V::WeylCharacter{DT,R}) -> WeylCharacter{DT,R}

Dual of a virtual character: each summand ``\\mathrm{V}(λ)`` maps to ``\\mathrm{V}(λ^*)``.

# Examples
```jldoctest
julia> using Semisimple

julia> ω1 = fundamental_weight(TypeA{2}, 1);

julia> dual(WeylCharacter(ω1))
A2(0, 1)
```
"""
function dual(V::WeylCharacter{DT,R}) where {DT,R}
  result = Dict{WeightLatticeElem{DT,R},Int}()
  for (λ, m) in V.terms
    λ_dual = dual(λ)
    result[λ_dual] = get(result, λ_dual, 0) + m
  end
  filter!(p -> !iszero(p.second), result)
  return WeylCharacter{DT,R}(result)
end

# ═══════════════════════════════════════════════════════════════════════════════
#  Adams operators
# ═══════════════════════════════════════════════════════════════════════════════

"""
    adams_operator(λ::WeightLatticeElem{DT,R}, k::Integer) -> Dict{SVector{R,Int}, BigInt}

Compute the `k`-th Adams operator ``ψ^k(\\mathrm{V}(λ))``, returned as a dictionary of
weight multiplicities (not decomposed into irreducibles).

The Adams operator scales every weight by `k`: if ``\\mathrm{V}(λ)`` has weight
multiplicity ``m(μ)``, then ``ψ^k(\\mathrm{V}(λ))`` has ``m(μ)`` at weight ``kμ``.
Multiplicities are stored as `BigInt` (propagated from
[`freudenthal_formula`](@ref)).

# Examples
```jldoctest
julia> using Semisimple

julia> m = adams_operator(fundamental_weight(TypeA{2}, 1), 2);

julia> length(m), m[[2, 0]]
(3, 1)
```
"""
function adams_operator(λ::WeightLatticeElem{DT,R}, k::Integer) where {DT,R}
  k >= 1 ||
    throw(ArgumentError("Adams operator index must be a positive integer, got k=$k"))

  # Use dominant_character + direct orbit expansion (avoids building
  # the full unscaled weight dict).
  return _expand_dominant_orbits(DT, dominant_character(λ), k)
end

# ═══════════════════════════════════════════════════════════════════════════════
#  Symmetric and exterior powers — Newton–Girard recurrence
# ═══════════════════════════════════════════════════════════════════════════════

# Caches: keyed by (DT, weight, power)
const _symmetric_power_cache = let b = _default_cache_budget()
  LRU{Tuple{Type,Any,Int},Any}(;
    maxsize=_cache_maxsize(b, _DEFAULT_SYM_POWER_FRAC),
    by=Base.summarysize,
  )
end
const _exterior_power_cache = let b = _default_cache_budget()
  LRU{Tuple{Type,Any,Int},Any}(;
    maxsize=_cache_maxsize(b, _DEFAULT_EXT_POWER_FRAC),
    by=Base.summarysize,
  )
end

# Typed accessors for the LRU caches.  The LRU values are `Any`; centralising the
# type assertion here ensures callers always get a concrete type without each call
# site having to remember the assertion.
#
# `@nospecialize` on keys and values keeps the LRU machinery (hashing, lookup,
# insertion, eviction closures) compiled once instead of once per Dynkin type;
# the cache keys themselves are built from coordinate vectors rather than
# `WeightLatticeElem`s for the same reason.
@inline function _get_tensor_cache(::Type{DT}, @nospecialize(key)) where {DT<:DynkinType}
  cached = get(_tensor_cache, key, nothing)
  cached === nothing && return nothing
  cached::WeylCharacter{DT,rank(DT)}
end

@inline function _get_dominant_cache(::Type{DT}, @nospecialize(key)) where {DT<:DynkinType}
  cached = get(_dominant_character_cache, key, nothing)
  cached === nothing && return nothing
  cached::Dict{SVector{rank(DT),Int},BigInt}
end

@inline function _get_sym_power_cache(::Type{DT}, @nospecialize(key)) where {DT<:DynkinType}
  cached = get(_symmetric_power_cache, key, nothing)
  cached === nothing && return nothing
  cached::WeylCharacter{DT,rank(DT)}
end

@inline function _get_ext_power_cache(::Type{DT}, @nospecialize(key)) where {DT<:DynkinType}
  cached = get(_exterior_power_cache, key, nothing)
  cached === nothing && return nothing
  cached::WeylCharacter{DT,rank(DT)}
end

function _set_tensor_cache!(@nospecialize(key), @nospecialize(value))
  _tensor_cache[key] = value
  return value
end

function _set_dominant_cache!(@nospecialize(key), @nospecialize(value))
  _dominant_character_cache[key] = value
  return value
end

function _set_sym_power_cache!(@nospecialize(key), @nospecialize(value))
  _symmetric_power_cache[key] = value
  return value
end

function _set_ext_power_cache!(@nospecialize(key), @nospecialize(value))
  _exterior_power_cache[key] = value
  return value
end

"""
    symmetric_power(λ::WeightLatticeElem{DT,R}, k::Integer) -> WeylCharacter{DT,R}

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

julia> spin = fundamental_weight(TypeB{3}, 3);  # B3 spin rep, dim 8

julia> Sym(6, spin)
B3(0, 0, 6) + B3(0, 0, 4) + B3(0, 0, 2) + B3(0, 0, 0)
```
"""
function symmetric_power(λ::WeightLatticeElem{DT,R}, k::Integer) where {DT,R}
  is_dominant(λ) || throw(ArgumentError("Weight must be dominant"))
  k < 0 && return WeylCharacter(DT)
  k == 0 && return WeylCharacter(WeightLatticeElem{DT,R}(zero(SVector{R,Int})))
  k == 1 && return WeylCharacter(λ)

  cache_key = (DT, λ.vec, k)
  cached = _get_sym_power_cache(DT, cache_key)
  cached !== nothing && return cached

  result = _symmetric_power_newton_girard(λ, k)

  _set_sym_power_cache!(cache_key, result)
  return result
end

# Generic Newton–Girard: uses Brauer–Klimyk for each Adams ⊗ power term
function _symmetric_power_newton_girard(λ::WeightLatticeElem{DT,R}, k::Integer) where {DT,R}
  result = WeylCharacter(DT)
  # Cache dominant character: all Adams operators for V(λ) use the same weights
  dom_mults = dominant_character(λ)

  adams = Dict{SVector{R,Int},BigInt}()
  sizehint!(adams, length(dom_mults))
  for r in 1:k
    empty!(adams)
    for (μ, m) in dom_mults
      adams[r * μ] = m
    end
    prev = symmetric_power(λ, k - r)

    for (μ, m) in prev.terms
      bk = _brauer_klimyk_dominant(adams, μ)
      addmul!(result, bk, m)
    end
  end

  _newton_girard_divide!(result, k)
  return result
end

function _newton_girard_divide!(result::WeylCharacter, k::Integer)
  for λv in keys(result.terms)
    q, r = divrem(result.terms[λv], k)
    iszero(r) || throw(
      DomainError(
        (coefficient=result.terms[λv], divisor=k),
        "Newton–Girard recurrence produced a non-integer coefficient at highest weight $λv: $(result.terms[λv]) / $k",
      ),
    )
    result.terms[λv] = q
  end
end

"""
    symmetric_power(V::WeylCharacter{DT,R}, k::Integer) -> WeylCharacter{DT,R}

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

julia> ω1 = fundamental_weight(TypeA{2}, 1);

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
function symmetric_power(V::WeylCharacter{DT,R}, k::Integer) where {DT,R}
  k < 0 && return WeylCharacter(DT)
  k == 0 && return WeylCharacter(WeightLatticeElem{DT,R}(zero(SVector{R,Int})))
  k == 1 && return V
  is_irreducible(V) && return symmetric_power(highest_weight(V), k)

  cache_key = (DT, V, k)
  cached = _get_sym_power_cache(DT, cache_key)
  cached !== nothing && return cached

  result = _symmetric_power_newton_girard_char(V, k)
  _set_sym_power_cache!(cache_key, result)
  return result
end

# Newton–Girard for a general virtual character V (not just a single irreducible).
# The dominant part of ψ^r(V) = Σᵢ mᵢ ψ^r(V(λᵢ)) is accumulated inline.
#
# Optimisation: pre-aggregate the base dominant character
#   base_dom[μ] = Σᵢ mᵢ · m_{V(λᵢ)}(μ)
# so that building adams for each r costs O(|base_dom|) rather than
# O(|V.terms| × avg_dom_char_size).
function _symmetric_power_newton_girard_char(
  V::WeylCharacter{DT,R}, k::Integer
) where {DT,R}
  result = WeylCharacter(DT)

  # Build base dominant character once (aggregated over all irreducible components).
  base_dom = Dict{SVector{R,Int},BigInt}()
  for (λ, m_λ) in V.terms
    for (μ_vec, m_μ) in dominant_character(λ)
      base_dom[μ_vec] = get(base_dom, μ_vec, BigInt(0)) + m_λ * m_μ
    end
  end

  adams = Dict{SVector{R,Int},BigInt}()
  sizehint!(adams, length(base_dom))
  for r in 1:k
    # Scale dominant weights by r: ψ^r scales each weight μ → r·μ.
    empty!(adams)
    for (μ_vec, w) in base_dom
      adams[r * μ_vec] = w
    end
    prev = symmetric_power(V, k - r)
    for (μ, m) in prev.terms
      bk = _brauer_klimyk_dominant(adams, μ)
      addmul!(result, bk, m)
    end
  end
  _newton_girard_divide!(result, k)
  return result
end

"""
    exterior_power(λ::WeightLatticeElem{DT,R}, k::Integer) -> WeylCharacter{DT,R}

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

julia> spin = fundamental_weight(TypeB{3}, 3);  # B3 spin rep, dim 8

julia> ⋀(6, spin)
B3(1, 0, 0) + B3(0, 1, 0)
```
"""
function exterior_power(λ::WeightLatticeElem{DT,R}, k::Integer) where {DT,R}
  is_dominant(λ) || throw(ArgumentError("Weight must be dominant"))
  k < 0 && return WeylCharacter(DT)
  k == 0 && return WeylCharacter(WeightLatticeElem{DT,R}(zero(SVector{R,Int})))
  k == 1 && return WeylCharacter(λ)
  k > degree(λ) && return WeylCharacter(DT)

  cache_key = (DT, λ.vec, k)
  cached = _get_ext_power_cache(DT, cache_key)
  cached !== nothing && return cached

  result = _exterior_power_newton_girard(λ, k)

  _set_ext_power_cache!(cache_key, result)
  return result
end

# Generic Newton–Girard: uses Brauer–Klimyk for each Adams ⊗ power term
function _exterior_power_newton_girard(λ::WeightLatticeElem{DT,R}, k::Integer) where {DT,R}
  result = WeylCharacter(DT)
  # Cache dominant character: all Adams operators for V(λ) use the same weights
  dom_mults = dominant_character(λ)

  adams = Dict{SVector{R,Int},BigInt}()
  sizehint!(adams, length(dom_mults))
  for r in 1:k
    empty!(adams)
    for (μ, m) in dom_mults
      adams[r * μ] = m
    end
    prev = exterior_power(λ, k - r)

    sign = iseven(r) ? -1 : 1
    for (μ, m) in prev.terms
      bk = _brauer_klimyk_dominant(adams, μ)
      addmul!(result, bk, sign * m)
    end
  end

  _newton_girard_divide!(result, k)
  return result
end

"""
    exterior_power(V::WeylCharacter{DT,R}, k::Integer) -> WeylCharacter{DT,R}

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

julia> ω1 = fundamental_weight(TypeA{3}, 1);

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
function exterior_power(V::WeylCharacter{DT,R}, k::Integer) where {DT,R}
  k < 0 && return WeylCharacter(DT)
  k == 0 && return WeylCharacter(WeightLatticeElem{DT,R}(zero(SVector{R,Int})))
  k == 1 && return V
  is_irreducible(V) && return exterior_power(highest_weight(V), k)

  cache_key = (DT, V, k)
  cached = _get_ext_power_cache(DT, cache_key)
  cached !== nothing && return cached

  result = _exterior_power_newton_girard_char(V, k)
  _set_ext_power_cache!(cache_key, result)
  return result
end

# Newton–Girard for a general virtual character V (not just a single irreducible).
# Mirror of _symmetric_power_newton_girard_char with alternating signs.
# Same pre-aggregation optimisation: base_dom is computed once before the r-loop.
function _exterior_power_newton_girard_char(V::WeylCharacter{DT,R}, k::Integer) where {DT,R}
  result = WeylCharacter(DT)

  base_dom = Dict{SVector{R,Int},BigInt}()
  for (λ, m_λ) in V.terms
    for (μ_vec, m_μ) in dominant_character(λ)
      base_dom[μ_vec] = get(base_dom, μ_vec, BigInt(0)) + m_λ * m_μ
    end
  end

  adams = Dict{SVector{R,Int},BigInt}()
  sizehint!(adams, length(base_dom))
  for r in 1:k
    empty!(adams)
    for (μ_vec, w) in base_dom
      adams[r * μ_vec] = w
    end
    prev = exterior_power(V, k - r)
    sign = iseven(r) ? -1 : 1
    for (μ, m) in prev.terms
      bk = _brauer_klimyk_dominant(adams, μ)
      addmul!(result, bk, sign * m)
    end
  end
  _newton_girard_divide!(result, k)
  return result
end

"""
    Sym(k::Integer, λ::WeightLatticeElem) -> WeylCharacter
    Sym(k::Integer, V::WeylCharacter) -> WeylCharacter

Compute the `k`-th symmetric power.  Shorthand for [`symmetric_power`](@ref).

# Examples
```jldoctest
julia> using Semisimple

julia> ω1 = fundamental_weight(TypeA{2}, 1);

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
Sym(k::Integer, λ::WeightLatticeElem) = symmetric_power(λ, k)
Sym(k::Integer, V::WeylCharacter) = symmetric_power(V, k)

"""
    ⋀(k::Integer, λ::WeightLatticeElem) -> WeylCharacter
    ⋀(k::Integer, V::WeylCharacter) -> WeylCharacter

Compute the `k`-th exterior power.  Shorthand for [`exterior_power`](@ref).

# Examples
```jldoctest
julia> using Semisimple

julia> ω1 = fundamental_weight(TypeA{3}, 1);

julia> ⋀(2, ω1) == WeylCharacter(fundamental_weight(TypeA{3}, 2))
true

julia> V = WeylCharacter(ω1);

julia> ⋀(2, V) == WeylCharacter(fundamental_weight(TypeA{3}, 2))
true
```
"""
⋀(k::Integer, λ::WeightLatticeElem) = exterior_power(λ, k)
⋀(k::Integer, V::WeylCharacter) = exterior_power(V, k)

# ═══════════════════════════════════════════════════════════════════════════════
#  Plethysm — Schur functor / composition of symmetric functions
# ═══════════════════════════════════════════════════════════════════════════════

# ─── Partitions of n ─────────────────────────────────────────────────────────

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

# ─── Plethysm main function ─────────────────────────────────────────────────

"""
    plethysm(λ::Vector{<:Integer}, μ::WeightLatticeElem{DT,R}) -> WeylCharacter{DT,R}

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

julia> ω1 = fundamental_weight(TypeA{3}, 1);

julia> plethysm([2], ω1) == Sym(2, ω1)
true

julia> plethysm([1, 1], ω1) == ⋀(2, ω1)
true

julia> plethysm([2, 1], ω1)  # Mixed symmetry: S_{(2,1)} functor
A3(1, 1, 0)
```
"""
function plethysm(λ::Vector{<:Integer}, μ::WeightLatticeElem{DT,R}) where {DT,R}
  is_dominant(μ) || throw(ArgumentError("Weight must be dominant"))
  all(>=(0), λ) || throw(ArgumentError("Partition parts must be non-negative"))
  issorted(λ; rev=true) ||
    throw(ArgumentError("Partition must be in weakly decreasing order"))

  n = sum(λ)
  n == 0 && return WeylCharacter(WeightLatticeElem{DT,R}(zero(SVector{R,Int})))
  n == 1 && return WeylCharacter(μ)

  # Precompute Adams operators ψ^i(V) as decomposed characters
  dom_mults = dominant_character(μ)
  adams = Vector{Dict{SVector{R,Int},BigInt}}(undef, n)
  for i in 1:n
    adams[i] = Dict{SVector{R,Int},BigInt}(i * ν => m for (ν, m) in dom_mults)
  end

  # Enumerate all partitions κ ⊢ n
  partitions = _partitions(n)

  # Accumulate in BigInt to avoid integer overflow.
  # Intermediate values (before division by n!) can exceed typemax(Int).
  big_result = Dict{WeightLatticeElem{DT,R},BigInt}()

  for κ in partitions
    # Compute S_n character value
    chi_val = _mn_char_val(λ, κ)
    iszero(chi_val) && continue

    # Compute class size
    classord = _classord(κ)
    coeff = chi_val * classord
    iszero(coeff) && continue

    # Form p_κ(V) = ψ^{κ₁}(V) ⊗ ψ^{κ₂}(V) ⊗ ...
    # Start with ψ^{κ₁}(V) decomposed into irreducibles
    prod = _vdecomp(DT, adams[κ[1]])

    for j in 2:length(κ)
      κ[j] <= 0 && break
      adams_j = _vdecomp(DT, adams[κ[j]])
      prod = _tensor_characters(prod, adams_j)
    end

    # Add coeff * prod to big_result (BigInt arithmetic throughout)
    for (ν, m) in prod.terms
      big_result[ν] = get(big_result, ν, BigInt(0)) + coeff * m
    end
  end

  # Divide by n! and convert back to Int
  n_fac = factorial(big(n))
  result = WeylCharacter(DT)
  for (ν, val) in big_result
    q, r = divrem(val, n_fac)
    iszero(r) || throw(
      DomainError(
        (coefficient=val, divisor=n_fac),
        "Plethysm for partition $λ and highest weight $μ produced a non-integer coefficient at $ν: $val / $n_fac",
      ),
    )
    iszero(q) && continue
    result.terms[ν] = Int(q)
  end

  return result
end

"""
    _vdecomp(::Type{DT}, dom_char::Dict{SVector{R,Int},<:Integer}) -> WeylCharacter{DT,R}
Virtual decomposition: given a character as a dict of weight multiplicities
(dominant weights only, as produced by Adams operators), decompose into
irreducibles using the Weyl orbit / alternating-dominant method.

This is the analogue of LiE's `Vdecomp` function.
"""
function _vdecomp(::Type{DT}, dom_char::Dict{SVector{R,Int},<:Integer}) where {DT,R}
  result = WeylCharacter(DT)
  for (ν, m) in dom_char
    iszero(m) && continue
    bk = _brauer_klimyk_dominant(
      Dict(ν => m), WeightLatticeElem{DT,R}(zero(SVector{R,Int}))
    )
    add!(result, bk)
  end
  return result
end

"""
    _tensor_characters(V::WeylCharacter{DT,R}, W::WeylCharacter{DT,R}) -> WeylCharacter{DT,R}

Tensor product of two virtual characters (each decomposed into irreducibles).
"""
function _tensor_characters(
  V::WeylCharacter{DT,R}, W::WeylCharacter{DT,R}
) where {DT,R}
  result = WeylCharacter(DT)
  for (λ, m_λ) in V.terms
    for (μ, m_μ) in W.terms
      # V(λ) ⊗ V(μ) via Brauer–Klimyk
      dom_λ = dominant_character(λ)
      bk = _brauer_klimyk_dominant(dom_λ, μ)
      addmul!(result, bk, m_λ * m_μ)
    end
  end
  filter!(p -> !iszero(p.second), result.terms)
  return result
end

# ═══════════════════════════════════════════════════════════════════════════════
#  character_from_weights — reconstruct irreducible decomposition
# ═══════════════════════════════════════════════════════════════════════════════

"""
    character_from_weights(::Type{DT}, multiplicities::Dict{SVector{R,Int}, <:Integer}) -> WeylCharacter{DT,R}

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

julia> ω1 = fundamental_weight(TypeA{2}, 1);

julia> character_from_weights(TypeA{2}, freudenthal_formula(ω1))
A2(1, 0)
```
"""
function character_from_weights(
  ::Type{DT}, multiplicities::Dict{SVector{R,Int},<:Integer}
) where {DT<:DynkinType,R}
  Cinv = cartan_matrix_inverse(DT)
  # Root-basis height: ht_root(λ) = Σᵢ (Σⱼ (C⁻¹)ⱼᵢ) λᵢ = (col sums of C⁻¹)·λ
  # This is strictly positive for positive roots and correctly identifies the
  # dominant weight as the unique maximum in each Weyl orbit.
  col_sums = SVector{R,Rational{Int}}(ntuple(i -> sum(Cinv[j, i] for j in 1:R), Val(R)))
  score = λ -> (sum(col_sums[i] * λ[i] for i in 1:R), all(>=(0), λ) ? 1 : 0)

  weights = Dict{WeightLatticeElem{DT,R},Int}()
  # Accumulate residual multiplicities in BigInt to tolerate any input value
  # type and avoid overflow during peeling subtractions.
  mults = Dict{SVector{R,Int},BigInt}(k => BigInt(v) for (k, v) in multiplicities)

  while !isempty(mults)
    best = argmax(score, keys(mults))

    all(>=(0), best) || throw(
      ArgumentError(
        "character_from_weights for type $(_type_name(DT)) expected Weyl-invariant multiplicities, but the highest remaining weight $(WeightLatticeElem{DT,R}(best)) is not dominant"
      ),
    )

    coeff = mults[best]
    best_wt = WeightLatticeElem{DT,R}(best)
    weights[best_wt] = get(weights, best_wt, 0) + Int(coeff)
    delete!(mults, best)

    # Subtract coeff copies of the Freudenthal multiplicities for V(best)
    sub_mults = freudenthal_formula(best_wt)
    for (μ, m) in sub_mults
      μ == best && continue  # already removed above
      mults[μ] = get(mults, μ, BigInt(0)) - coeff * m
      iszero(mults[μ]) && delete!(mults, μ)
    end
  end

  filter!(p -> !iszero(p.second), weights)
  return WeylCharacter{DT,R}(weights)
end

# ═══════════════════════════════════════════════════════════════════════════════
#  Representation invariants
# ═══════════════════════════════════════════════════════════════════════════════

"""
    dynkin_index(λ::WeightLatticeElem{DT,R}) -> Rational{BigInt}

Compute the Dynkin index of the irreducible representation ``\\mathrm{V}(λ)``:

```math
\\ell(λ) = \\frac{\\dim \\mathrm{V}(λ)}{2 \\dim \\mathfrak{g}} \\cdot (λ,\\, λ + 2ρ)
```

where `ρ` is the Weyl vector, `\\dim \\mathfrak{g}` is the dimension of the Lie
algebra, and the bilinear form is normalized so long roots have squared length
2.

For the adjoint representation, the Dynkin index equals the dual Coxeter number.
The result is always a non-negative half-integer.

# Examples
```jldoctest
julia> using Semisimple

julia> dynkin_index(fundamental_weight(TypeA{2}, 1))
1//2

julia> dynkin_index(fundamental_weight(TypeE{8}, 8))
30//1
```
"""
function dynkin_index(λ::WeightLatticeElem{DT,R}) where {DT,R}
  is_dominant(λ) || throw(ArgumentError("Weight must be dominant"))
  iszero(λ) && return Rational{BigInt}(0)

  ρ = weyl_vector(DT)
  dim_λ = degree(DT, λ)
  dim_g = dimension(DT)
  λ_plus_2ρ = λ + 2 * ρ
  # Normalize so long roots have (θ,θ)=2 (standard Killing form convention)
  RS = RootSystem(DT)
  θ = highest_root(RS)
  θ_w = WeightLatticeElem{DT,R}(cartan_matrix(DT) * θ.vec)
  θ_sq = dot(θ_w, θ_w)
  numer = Rational{BigInt}(dim_λ) * dot(λ, λ_plus_2ρ)
  denom = Rational{BigInt}(dim_g) * θ_sq
  return numer//denom
end

"""
    casimir_eigenvalue(λ::WeightLatticeElem{DT,R}) -> Rational{Int}

Compute the eigenvalue of the quadratic Casimir operator on the irreducible
representation ``\\mathrm{V}(λ)``:

```math
c(λ) = \\frac{2\\,(λ,\\, λ + 2ρ)}{(θ, θ)}
```

where ``(\\cdot,\\cdot)`` is the Cartan bilinear form and ``θ`` is the
highest root. The normalization ensures long roots have squared length 2.

# Examples
```jldoctest
julia> using Semisimple

julia> casimir_eigenvalue(fundamental_weight(TypeA{2}, 1))
8//3

julia> casimir_eigenvalue(fundamental_weight(TypeB{3}, 3))
21//4
```
"""
function casimir_eigenvalue(λ::WeightLatticeElem{DT,R}) where {DT,R}
  is_dominant(λ) || throw(ArgumentError("Weight must be dominant"))
  ρ = weyl_vector(DT)
  RS = RootSystem(DT)
  θ = highest_root(RS)
  θ_w = WeightLatticeElem{DT,R}(cartan_matrix(DT) * θ.vec)
  return 2 * dot(λ, λ + 2 * ρ) // dot(θ_w, θ_w)
end

"""
    congruency_class(λ::WeightLatticeElem{DT,R}) -> Union{Int, Tuple{Int,Int}}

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

julia> congruency_class(fundamental_weight(TypeA{2}, 1))
1

julia> congruency_class(fundamental_weight(TypeD{4}, 1))
(1, 1)
```
"""
function congruency_class end

function congruency_class(λ::WeightLatticeElem{TypeA{N},N}) where {N}
  # Σ i·λᵢ mod (N+1)
  s = 0
  for i in 1:N
    s += i * λ.vec[i]
  end
  return mod(s, N + 1)
end

function congruency_class(λ::WeightLatticeElem{TypeB{N},N}) where {N}
  # λ_N mod 2
  return mod(λ.vec[N], 2)
end

function congruency_class(λ::WeightLatticeElem{TypeC{N},N}) where {N}
  # Σ λᵢ for odd i, mod 2
  s = 0
  for i in 1:2:N
    s += λ.vec[i]
  end
  return mod(s, 2)
end

function congruency_class(λ::WeightLatticeElem{TypeD{N},N}) where {N}
  if iseven(N)
    # Z/2 × Z/2 center
    # First component: (Σ_{i odd, 1≤i≤N-1} λ_i) mod 2
    # Second component: (Σ_{i odd, 1≤i≤N-3} λ_i + λ_N) mod 2
    a = 0
    b = 0
    for i in 1:2:(N - 1)
      a += λ.vec[i]
    end
    for i in 1:2:(N - 3)
      b += λ.vec[i]
    end
    b += λ.vec[N]
    return (mod(a, 2), mod(b, 2))
  else
    # Z/4 center
    # class(ω_i) = 2i mod 4 for i < N-1, ω_{N-1} → 1, ω_N → 3
    s = 0
    for i in 1:(N - 2)
      s += mod(2 * i, 4) * λ.vec[i]
    end
    s += λ.vec[N - 1] + 3 * λ.vec[N]
    return mod(s, 4)
  end
end

function congruency_class(λ::WeightLatticeElem{TypeE{6},6})
  # Classes: ω₁→1, ω₂→0, ω₃→2, ω₄→0, ω₅→1, ω₆→2
  return mod(λ.vec[1] + 2 * λ.vec[3] + λ.vec[5] + 2 * λ.vec[6], 3)
end

function congruency_class(λ::WeightLatticeElem{TypeE{7},7})
  # λ₂ + λ₅ + λ₇ mod 2
  return mod(λ.vec[2] + λ.vec[5] + λ.vec[7], 2)
end

function congruency_class(λ::WeightLatticeElem{TypeE{8},8})
  return 0
end

function congruency_class(λ::WeightLatticeElem{TypeF4,4})
  return 0
end

function congruency_class(λ::WeightLatticeElem{TypeG2,2})
  return 0
end

"""
    is_self_dual(λ::WeightLatticeElem{DT,R}) -> Bool

Return `true` if the irreducible representation ``\\mathrm{V}(λ)`` is
isomorphic to its dual ``\\mathrm{V}(λ)^*``, i.e. if ``λ = -w_0(λ)``.

# Examples
```jldoctest
julia> using Semisimple

julia> is_self_dual(fundamental_weight(TypeA{2}, 1))
false

julia> is_self_dual(WeightLatticeElem(TypeA{2}, [1, 1]))
true

julia> is_self_dual(fundamental_weight(TypeB{3}, 1))
true
```
"""
function is_self_dual(λ::WeightLatticeElem{DT,R}) where {DT,R}
  return dual(λ) == λ
end

"""
    frobenius_schur_indicator(λ::WeightLatticeElem{DT,R}) -> Int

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

julia> frobenius_schur_indicator(fundamental_weight(TypeA{2}, 1))
0

julia> frobenius_schur_indicator(WeightLatticeElem(TypeA{2}, [1, 1]))
1

julia> frobenius_schur_indicator(fundamental_weight(TypeC{2}, 1))
-1
```
"""
function frobenius_schur_indicator(λ::WeightLatticeElem{DT,R}) where {DT,R}
  is_self_dual(λ) || return 0

  RS = RootSystem(DT)
  # Compute ⟨δ, λ⟩ where δ = Σ_{α>0} α∨
  # ⟨α∨, λ⟩ = Σ_i c_i λ_i where α∨ = Σ c_i α_i∨
  s = 0
  for cr in RS.positive_coroots_list
    for i in 1:R
      s += cr[i] * λ.vec[i]
    end
  end
  return iseven(s) ? 1 : -1
end

"""
    adjoint_representation(::Type{DT}) -> WeylCharacter{DT}

Return the character of the adjoint representation of the Lie algebra of type `DT`.
The highest weight is the highest root `θ`.

For a simple type, the adjoint is a single irreducible. For a product type
`DT = T₁ × T₂ × ⋯`, the adjoint is the direct sum of the factor adjoints, each
embedded in the product weight space with zeros in the other factor slots.

# Examples
```jldoctest
julia> using Semisimple

julia> degree(adjoint_representation(TypeA{3}))
15

julia> degree(adjoint_representation(TypeE{8}))
248

julia> PDT = ProductDynkinType{Tuple{TypeA{2},TypeB{2}}};

julia> degree(adjoint_representation(PDT))
18

julia> adjoint_representation(PDT)
A2 × B2(1, 1, 0, 0) + A2 × B2(0, 0, 0, 2)
```
"""
function adjoint_representation(::Type{DT}) where {DT<:SimpleDynkinType}
  RS = RootSystem(DT)
  R = rank(DT)
  θ = highest_root(RS)
  # Convert θ from root coords to weight coords: λ = Cθ where C is Cartan matrix
  C = cartan_matrix(DT)
  θ_w = C * θ.vec
  return WeylCharacter(WeightLatticeElem{DT,R}(SVector{R,Int}(θ_w)))
end

adjoint_representation(dt::DynkinType) = adjoint_representation(typeof(dt))

function adjoint_representation(::Type{PDT}) where {Ts,PDT<:ProductDynkinType{Ts}}
  R = rank(PDT)
  result = WeylCharacter{PDT,R}(Dict{WeightLatticeElem{PDT,R},Int}())
  offset = 0
  for T in Ts.parameters
    r = rank(T)
    RS_T = RootSystem(T)
    θ = highest_root(RS_T)
    C = cartan_matrix(T)
    θ_w_local = C * θ.vec  # SVector{r,Int} in fundamental weight coords of T
    # Embed into the product weight space: zeros for all other factor slots
    full_vec = zeros(Int, R)
    for j in 1:r
      full_vec[offset + j] = Int(θ_w_local[j])
    end
    λ = WeightLatticeElem{PDT,R}(SVector{R,Int}(full_vec))
    result = result + WeylCharacter(λ)
    offset += r
  end
  return result
end
