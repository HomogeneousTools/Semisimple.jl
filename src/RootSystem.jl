# Root systems; the data is computed once per Dynkin type and kept in it.

export RootSystem, RootSpaceElem
export simple_roots, simple_root, positive_roots, positive_root
export negative_roots, negative_root, roots, root
export n_roots, n_simple_roots, highest_root, highest_short_root, highest_coroot
export simple_coroots, positive_coroots
export is_root, is_positive_root, height
export dot, coefficients, coxeter_coefficients, dual_coxeter_coefficients, coxeter_number,
  dual_coxeter_number, degrees_fundamental_invariants

import LinearAlgebra: dot

# `_rse` / `_wle` are the raw constructors; the public ones validate.
"""
    RootSpaceElem

An element of the root space for Dynkin type `DT` of rank `R`,
stored as an `Vector{Int}` of coordinates in the simple root basis.

# Examples
```jldoctest
julia> using Semisimple

julia> RootSpaceElem(TypeA(2), [1, 1])
α1 + α2
```
"""
struct RootSpaceElem
  type::DynkinType
  vec::Vector{Int}
  global _rse(dt::DynkinType, v::Vector{Int}) = new(dt, v)
end
"""
    RootSystem

A root system for the Dynkin type `DT` of rank `R`. The data is built once
at runtime and cached per Dynkin type.

Fields:
- `positive_roots_list`: `Vector{Vector{Int}}` of positive roots,
  ordered by non-decreasing height (`pos_roots[end]` is the highest root).
- `positive_coroots_list`: `Vector{Vector{Int}}` of positive coroots,
  in the same order as the roots.
- `refl`: `Matrix{UInt}` reflection table of size `R × N` — `refl[s, i]` =
  index of `s_s(α_i)` among positive roots, or 0 if the result is negative.
- `highest_coroot_idx`: the index of the positive coroot with greatest height
  (= index of the highest short root in `positive_roots_list`).

# Examples
```jldoctest
julia> using Semisimple

julia> RootSystem(TypeA(2))
Root system of type A2, rank 2 with 3 positive roots
```
"""
struct RootSystem
  type::DynkinType
  positive_roots_list::Vector{Vector{Int}}
  positive_coroots_list::Vector{Vector{Int}}
  refl::Matrix{UInt}
  highest_coroot_idx::Int
end

function RootSpaceElem(dt::DynkinType, v::AbstractVector{<:Integer})
  length(v) == rank(dt) ||
    throw(ArgumentError("Vector length $(length(v)) does not match rank $(rank(dt))"))
  _rse(dt, Vector{Int}(v))
end
RootSpaceElem(dt::DynkinType, v::Tuple{Vararg{Integer}}) =
  RootSpaceElem(dt, collect(Int, v))

"""
    coefficients(r::RootSpaceElem) -> Vector{Int}
    coefficients(w::WeightLatticeElem) -> Vector{Int}

Return the coordinate vector of a root space element (in the simple root basis)
or of a weight lattice element (in the fundamental weight basis).

# Examples
```jldoctest
julia> using Semisimple

julia> coefficients(RootSpaceElem(TypeA(2), [1, 1])) == [1, 1]
true
```
"""
coefficients(r::RootSpaceElem) = r.vec
Base.:+(a::RootSpaceElem, b::RootSpaceElem) = _rse(_same(a.type, b.type), a.vec + b.vec)
Base.:-(a::RootSpaceElem, b::RootSpaceElem) = _rse(_same(a.type, b.type), a.vec - b.vec)
Base.:-(a::RootSpaceElem) = _rse(a.type, -a.vec)
Base.:*(n::Integer, a::RootSpaceElem) = _rse(a.type, n * a.vec)
Base.:*(a::RootSpaceElem, n::Integer) = n * a
Base.:(==)(a::RootSpaceElem, b::RootSpaceElem) = a.type == b.type && a.vec == b.vec
Base.isequal(a::RootSpaceElem, b::RootSpaceElem) = a == b
Base.hash(a::RootSpaceElem, h::UInt) = hash(a.vec, h)
Base.zero(a::RootSpaceElem) = _rse(a.type, zero(a.vec))
Base.iszero(a::RootSpaceElem) = iszero(a.vec)
"""
    height(r::RootSpaceElem) -> Int

Sum of coefficients in the simple root expansion.

# Examples
```jldoctest
julia> using Semisimple

julia> height(RootSpaceElem(TypeA(2), [1, 1]))
2
```
"""
height(r::RootSpaceElem) = sum(r.vec)

function _show_combination(io::IO, type::DynkinType, vec, letter::String)
  if get(io, :compact, _compact_display[])
    print(io, type.name, "[", join(vec, ","), "]")
    return nothing
  end
  first_term = true
  for (i, c) in enumerate(vec)
    c == 0 && continue
    a = abs(c)
    print(io, first_term ? (c < 0 ? "-" : "") : (c < 0 ? " - " : " + "))
    a == 1 || print(io, a)
    print(io, letter, i)
    first_term = false
  end
  first_term && print(io, "0")
  nothing
end
Base.show(io::IO, r::RootSpaceElem) = _show_combination(io, r.type, r.vec, "α")

Base.:(==)(a::RootSystem, b::RootSystem) =
  a.type == b.type && a.positive_roots_list == b.positive_roots_list &&
  a.positive_coroots_list == b.positive_coroots_list &&
  a.refl == b.refl && a.highest_coroot_idx == b.highest_coroot_idx

function _rootdata(dt::DynkinType)
  cached = @atomic :acquire dt.rootdata
  cached === nothing || return cached
  lock(_lock)
  try
    cached = @atomic :acquire dt.rootdata
    cached === nothing || return cached
    pos_roots, pos_coroots, refl = _compute_positive_roots_and_reflections(
      dt.cartan, dt.rank
    )
    data = RootData(pos_roots, pos_coroots, refl, _highest_coroot_index(pos_coroots))
    @atomic :release dt.rootdata = data
    return data
  finally
    unlock(_lock)
  end
end

function RootSystem(dt::DynkinType)
  d = _rootdata(dt)
  RootSystem(
    dt, d.positive_roots_list, d.positive_coroots_list, d.refl, d.highest_coroot_idx
  )
end

function _root_height(v)
  total = zero(Int)
  @inbounds for x in v
    total += x
  end
  return total
end

function _highest_coroot_index(pos_coroots)
  best_idx = 1
  best_height = _root_height(pos_coroots[1])
  for i in 2:length(pos_coroots)
    h = _root_height(pos_coroots[i])
    if h > best_height
      best_idx = i
      best_height = h
    end
  end
  return best_idx
end

function _is_nonnegative(v)
  @inbounds for x in v
    x < 0 && return false
  end
  return true
end

function _sort_positive_root_data(pos_roots, pos_coroots, refl_data, rk)
  n_pos = length(pos_roots)
  heights = [_root_height(r) for r in pos_roots]
  perm = sortperm(heights; alg=MergeSort)
  inv_perm = Vector{Int}(undef, n_pos)
  for (new_i, old_i) in enumerate(perm)
    inv_perm[old_i] = new_i
  end

  sorted_roots = pos_roots[perm]
  sorted_coroots = pos_coroots[perm]
  refl = zeros(UInt, rk, n_pos)
  for ((s, old_i), old_v) in refl_data
    if 1 <= s <= rk && 1 <= old_i <= n_pos
      new_i = inv_perm[old_i]
      new_v = old_v == 0 ? UInt(0) : UInt(inv_perm[old_v])
      refl[s, new_i] = new_v
    end
  end

  return sorted_roots, sorted_coroots, refl
end

function _compute_positive_roots_and_reflections(C::AbstractMatrix{Int}, rk::Int)
  pos_roots = [zeros(Int, rk) for _ in 1:rk]
  pos_coroots = [zeros(Int, rk) for _ in 1:rk]
  for i in 1:rk
    pos_roots[i][i] = 1
    pos_coroots[i][i] = 1
  end

  root_index = Dict{Vector{Int},Int}()
  for i in 1:rk
    root_index[pos_roots[i]] = i
  end

  refl_data = Dict{Tuple{Int,Int},UInt}()
  for s in 1:rk
    refl_data[(s, s)] = 0
  end

  i = 1
  while i <= length(pos_roots)
    for s in 1:rk
      haskey(refl_data, (s, i)) && continue

      root_i = pos_roots[i]
      coroot_i = pos_coroots[i]

      pairing = zero(Int)
      copairing = zero(Int)
      @inbounds for j in 1:rk
        pairing += C[s, j] * root_i[j]
        copairing += coroot_i[j] * C[j, s]
      end
      pairing * copairing < 4 ||
        error("Non-finite Cartan data encountered while enumerating positive roots")

      new_root = copy(root_i)
      new_root[s] -= pairing
      new_coroot = copy(coroot_i)
      new_coroot[s] -= copairing
      _is_nonnegative(new_root) ||
        error("Positive-root reflection unexpectedly left the positive cone")
      idx = get(root_index, new_root, 0)
      if idx == 0
        push!(pos_roots, new_root)
        push!(pos_coroots, new_coroot)
        idx = length(pos_roots)
        root_index[new_root] = idx
      end
      refl_data[(s, i)] = UInt(idx)
      refl_data[(s, idx)] = UInt(i)
    end
    i += 1
  end

  return _sort_positive_root_data(pos_roots, pos_coroots, refl_data, rk)
end

Base.show(io::IO, RS::RootSystem) = print(
  io,
  "Root system of type $(RS.type), rank $(rank(RS.type)) with $(n_positive_roots(RS)) positive roots",
)

"""
    n_simple_roots(RS::RootSystem) -> Int

Return the number of simple roots, equal to the rank of the root system.

# Examples
```jldoctest
julia> using Semisimple

julia> n_simple_roots(RootSystem(TypeA(2)))
2
```
"""
n_simple_roots(RS::RootSystem) = rank(RS.type)
"""
    n_positive_roots(RS::RootSystem) -> Int

Return the number of positive roots.

# Examples
```jldoctest
julia> using Semisimple

julia> n_positive_roots(RootSystem(TypeA(2)))
3
```
"""
n_positive_roots(RS::RootSystem) = length(RS.positive_roots_list)
"""
    n_roots(RS::RootSystem) -> Int

Return the total number of roots (positive and negative).

# Examples
```jldoctest
julia> using Semisimple

julia> n_roots(RootSystem(TypeA(2)))
6
```
"""
n_roots(RS::RootSystem) = 2 * n_positive_roots(RS)

"""
    simple_root(RS::RootSystem, i) -> RootSpaceElem

Return the `i`-th simple root.

# Examples
```jldoctest
julia> using Semisimple

julia> simple_root(RootSystem(TypeA(2)), 1)
α1
```
"""
function simple_root(RS::RootSystem, i::Integer)
  1 <= i <= rank(RS.type) || throw(BoundsError("simple root index $i out of range"))
  _rse(RS.type, RS.positive_roots_list[i])
end
"""
    simple_roots(RS::RootSystem) -> Vector{RootSpaceElem}

Return all simple roots.

# Examples
```jldoctest
julia> using Semisimple

julia> simple_roots(RootSystem(TypeA(2)))
2-element Vector{RootSpaceElem}:
 α1
 α2
```
"""
simple_roots(RS::RootSystem) =
  [_rse(RS.type, RS.positive_roots_list[i]) for i in 1:rank(RS.type)]
"""
    positive_root(RS::RootSystem, i) -> RootSpaceElem

Return the `i`-th positive root.

# Examples
```jldoctest
julia> using Semisimple

julia> positive_root(RootSystem(TypeA(2)), 3)
α1 + α2
```
"""
positive_root(RS::RootSystem, i::Integer) = _rse(RS.type, RS.positive_roots_list[i])
"""
    positive_roots(RS::RootSystem) -> Vector{RootSpaceElem}

Return all positive roots.

# Examples
```jldoctest
julia> using Semisimple

julia> length(positive_roots(RootSystem(TypeA(2))))
3
```
"""
positive_roots(RS::RootSystem) = [_rse(RS.type, v) for v in RS.positive_roots_list]
"""
    negative_root(RS::RootSystem, i) -> RootSpaceElem

Return the `i`-th negative root (negative of the `i`-th positive root).

# Examples
```jldoctest
julia> using Semisimple

julia> negative_root(RootSystem(TypeA(2)), 1)
-α1
```
"""
negative_root(RS::RootSystem, i::Integer) = _rse(RS.type, -RS.positive_roots_list[i])
"""
    negative_roots(RS::RootSystem) -> Vector{RootSpaceElem}

Return all negative roots.

# Examples
```jldoctest
julia> using Semisimple

julia> length(negative_roots(RootSystem(TypeA(2))))
3
```
"""
negative_roots(RS::RootSystem) = [_rse(RS.type, -v) for v in RS.positive_roots_list]
"""
    roots(RS::RootSystem) -> Vector{RootSpaceElem}

Return all roots (positive followed by negative).

# Examples
```jldoctest
julia> using Semisimple

julia> length(roots(RootSystem(TypeA(2))))
6
```
"""
roots(RS::RootSystem) = vcat(positive_roots(RS), negative_roots(RS))
"""
    root(RS::RootSystem, i) -> RootSpaceElem

Return the `i`-th root. Indices 1..n_pos are positive roots,
n_pos+1..2*n_pos are negative roots.

# Examples
```jldoctest
julia> using Semisimple

julia> root(RootSystem(TypeA(2)), 4)
-α1
```
"""
function root(RS::RootSystem, i::Integer)
  np = n_positive_roots(RS)
  1 <= i <= np && return positive_root(RS, i)
  np < i <= 2 * np && return negative_root(RS, i - np)
  throw(BoundsError("root index $i out of range"))
end
"""
    simple_coroots(RS::RootSystem) -> Vector{RootSpaceElem}

Return the simple coroots.

# Examples
```jldoctest
julia> using Semisimple

julia> simple_coroots(RootSystem(TypeA(2))) == simple_roots(RootSystem(TypeA(2)))
true
```
"""
simple_coroots(RS::RootSystem) =
  [_rse(RS.type, RS.positive_coroots_list[i]) for i in 1:rank(RS.type)]
"""
    positive_coroots(RS::RootSystem) -> Vector{RootSpaceElem}

Return all positive coroots.

# Examples
```jldoctest
julia> using Semisimple

julia> length(positive_coroots(RootSystem(TypeB(2))))
4
```
"""
positive_coroots(RS::RootSystem) = [_rse(RS.type, v) for v in RS.positive_coroots_list]
"""
    highest_root(RS::RootSystem) -> RootSpaceElem

Return the highest root. Positive roots are ordered by non-decreasing height,
so the highest root is always the last positive root.

# Examples
```jldoctest
julia> using Semisimple

julia> highest_root(RootSystem(TypeA(2)))
α1 + α2
```
"""
highest_root(RS::RootSystem) = positive_root(RS, n_positive_roots(RS))
"""
    highest_coroot(RS::RootSystem) -> RootSpaceElem

Return the highest coroot ``\\theta^\\vee``: the positive coroot of greatest height.
This is the coroot of the highest short root.

The index is precomputed when the root system is built and stored in
`RS.highest_coroot_idx`.

# Examples
```jldoctest
julia> using Semisimple

julia> highest_coroot(RootSystem(TypeA(2)))
α1 + α2
```
"""
highest_coroot(RS::RootSystem) =
  _rse(RS.type, RS.positive_coroots_list[RS.highest_coroot_idx])
"""
    highest_short_root(RS::RootSystem) -> RootSpaceElem

Return the highest short root: the positive root of minimal length that has
greatest height among all short positive roots.

For simply-laced types (A, D, E), every root has the same length, so this
coincides with `highest_root`.

The index equals `RS.highest_coroot_idx`, precomputed when the root system is built.

# Examples
```jldoctest
julia> using Semisimple

julia> RS = RootSystem(TypeB(2));

julia> coefficients(highest_short_root(RS))
2-element Vector{Int64}:
 1
 1

julia> RS_G2 = RootSystem(TypeG2);

julia> coefficients(highest_short_root(RS_G2))
2-element Vector{Int64}:
 2
 1
```
"""
highest_short_root(RS::RootSystem) = positive_root(RS, RS.highest_coroot_idx)

_coxeter((c, N)::Factor) =
  if c == 'A'
    ones(Int, N)
  elseif c == 'B'
    [i == 1 ? 1 : 2 for i in 1:N]
  elseif c == 'C'
    [i == N ? 1 : 2 for i in 1:N]
  elseif c == 'D'
    [(i == 1 || i >= N - 1) ? 1 : 2 for i in 1:N]
  elseif c == 'E'
    ([1, 2, 2, 3, 2, 1], [2, 2, 3, 4, 3, 2, 1], [2, 3, 4, 6, 5, 4, 3, 2])[N - 5]
  elseif c == 'F'
    [2, 3, 4, 2]
  else
    [3, 2]
  end
_dual_coxeter((c, N)::Factor) =
  if c == 'B'
    (N == 2 ? [1, 1] : [(i == 1 || i == N) ? 1 : 2 for i in 1:N])
  elseif c == 'C'
    ones(Int, N)
  elseif c == 'F'
    [1, 2, 3, 2]
  elseif c == 'G'
    [1, 2]
  else
    _coxeter((c, N))
  end
_degrees((c, N)::Factor) =
  if c == 'A'
    collect(2:(N + 1))
  elseif c == 'B' || c == 'C'
    collect(2:2:(2N))
  elseif c == 'D'
    [collect(2:2:(2N - 2)); N]
  elseif c == 'E'
    ([2, 5, 6, 8, 9, 12], [2, 6, 8, 10, 12, 14, 18], [2, 8, 12, 14, 18, 20, 24, 30])[N - 5]
  elseif c == 'F'
    [2, 6, 8, 12]
  else
    [2, 6]
  end
_percomponent(f, dt::DynkinType) = reduce(vcat, map(f, dt.factors))
"""
    coxeter_coefficients(DT::DynkinType) -> Vector{Int}
    coxeter_coefficients(dt::DT) -> Vector{Int}

Return the **Coxeter labels** (also called marks): the coefficients of the
highest root in the simple root basis:
``\\theta = \\sum_i m_i \\alpha_i``

These are not the Weyl group exponents; the degrees of fundamental invariants
are returned by [`degrees_fundamental_invariants`](@ref), and the exponents are
those degrees minus 1.

# Examples
```jldoctest
julia> using Semisimple

julia> coxeter_coefficients(TypeA(3))
3-element Vector{Int64}:
 1
 1
 1

julia> coxeter_coefficients(TypeB(2))
2-element Vector{Int64}:
 1
 2
```
"""
coxeter_coefficients(dt::DynkinType) = _percomponent(_coxeter, dt)
"""
    dual_coxeter_coefficients(DT::DynkinType) -> Vector{Int}
    dual_coxeter_coefficients(dt::DT) -> Vector{Int}

Return the **dual Coxeter coefficients**: the coefficients of simple roots in the
highest short root of the dual root system (Langlands dual). The dual Coxeter number
is ``h^\\vee = 1 + \\sum_i n_i^\\vee``.

For simply-laced types (A, D, E) all roots have the same length, so these equal the
Coxeter coefficients. For B, C, F4, and G2 they differ.

# Examples
```jldoctest
julia> using Semisimple

julia> dual_coxeter_coefficients(TypeB(2))
2-element Vector{Int64}:
 1
 1

julia> dual_coxeter_coefficients(TypeG2)
2-element Vector{Int64}:
 1
 2
```
"""
dual_coxeter_coefficients(dt::DynkinType) = _percomponent(_dual_coxeter, dt)
"""
    degrees_fundamental_invariants(DT::DynkinType) -> Vector{Int}
    degrees_fundamental_invariants(dt::DT) -> Vector{Int}

Return the degrees of the fundamental invariants of the Weyl group action on the
polynomial ring.

# Examples
```jldoctest
julia> using Semisimple

julia> degrees_fundamental_invariants(TypeA(2))
2-element Vector{Int64}:
 2
 3

julia> degrees_fundamental_invariants(TypeB(3))
3-element Vector{Int64}:
 2
 4
 6

julia> degrees_fundamental_invariants(TypeD(4))
4-element Vector{Int64}:
 2
 4
 6
 4

julia> degrees_fundamental_invariants(TypeG2)
2-element Vector{Int64}:
 2
 6
```
"""
degrees_fundamental_invariants(dt::DynkinType) = _percomponent(_degrees, dt)
"""
    coxeter_number(DT::DynkinType) -> Int
    coxeter_number(dt::DT) -> Int

Return the **Coxeter number** ``h`` of the Dynkin type, defined as
``h = 1 + \\sum_i m_i``
where ``m_i`` are the Coxeter coefficients (coefficients of the highest root).

The Coxeter number is the order of a Coxeter element (product of all simple reflections)
in the Weyl group.

# Examples
```jldoctest
julia> using Semisimple

julia> coxeter_number(TypeA(1))
2

julia> coxeter_number(TypeA(3))
4

julia> coxeter_number(TypeG2)
6
```
"""
coxeter_number(dt::DynkinType) = 1 + sum(coxeter_coefficients(dt))
"""
    dual_coxeter_number(DT::DynkinType) -> Int
    dual_coxeter_number(dt::DT) -> Int

Return the **dual Coxeter number** ``h^\\vee`` of the Dynkin type, which is the Coxeter
number of the Langlands dual root system.

# Examples
```jldoctest
julia> using Semisimple

julia> dual_coxeter_number(TypeA(1))
2

julia> dual_coxeter_number(TypeA(3))
4

julia> dual_coxeter_number(TypeB(2))
3

julia> dual_coxeter_number(TypeG2)
4
```
"""
dual_coxeter_number(dt::DynkinType) = 1 + sum(dual_coxeter_coefficients(dt))

"""
    is_root(RS::RootSystem, v::RootSpaceElem) -> Bool

Check whether `v` is a root.

# Examples
```jldoctest
julia> using Semisimple

julia> RS = RootSystem(TypeA(2));

julia> is_root(RS, RootSpaceElem(TypeA(2), [1, 1]))
true
```
"""
is_root(RS::RootSystem, v::RootSpaceElem) =
  is_positive_root(RS, v) || is_positive_root(RS, -v)
"""
    is_positive_root(RS::RootSystem, v::RootSpaceElem) -> Bool

Check whether `v` is a positive root.

# Examples
```jldoctest
julia> using Semisimple

julia> RS = RootSystem(TypeA(2));

julia> is_positive_root(RS, RootSpaceElem(TypeA(2), [-1, 0]))
false
```
"""
function is_positive_root(RS::RootSystem, v::RootSpaceElem)
  s = @atomic :acquire RS.type.rootset
  if s === nothing
    s = Set(RS.positive_roots_list)
    @atomic :release RS.type.rootset = s
  end
  v.vec in s
end

"""
    dot(a::RootSpaceElem, b::RootSpaceElem) -> Rational{Int}

Inner product of two root space elements using the symmetrized Cartan form.

``(α, β) = αᵀ \\operatorname{diag}(d) C β``
"""
function dot(a::RootSpaceElem, b::RootSpaceElem)
  B = _same(a.type, b.type).bilinear
  s = 0
  @inbounds for j in 1:length(b.vec), i in 1:length(a.vec)
    s += a.vec[i] * B[i, j] * b.vec[j]
  end
  Rational{Int}(s)
end
