# Weyl orbit traversal (LiE-style), with the family and rank as runtime values.

# family tag, subtype, dimension of the ε-space, permutation size
_weylloop_params((c, N)::Factor) =
  if c == 'A'
    (1, :A, N + 1, N + 1)
  elseif c == 'B'
    (2, :B, N, N)
  elseif c == 'C'
    (3, :B, N, N)
  elseif c == 'D'
    (4, :D, N, N)
  elseif c == 'E'
    ((5, :D, 6, 5), (6, :A, 8, 8), (7, :D, 8, 8))[N - 5]
  elseif c == 'F'
    (8, :B, 4, 4)
  else
    (9, :A, 3, 3)
  end

function _w2e!(family::Int, e, w, N::Int)
  @inbounds if family === 1      # A
    s = 0
    e[N + 1] = 0
    for i in N:-1:1
      s += w[i]
      e[i] = s
    end
  elseif family === 2 || family === 3 || family === 4  # B, C, D
    k = family === 3 ? 1 : 2
    s = family === 4 ? w[N] - w[N - 1] : w[N]
    e[N] = s
    for i in (N - 1):-1:1
      s += k * w[i]
      e[i] = s
    end
  elseif family === 5 || family === 7  # E6, E8 (LiE's w2eE68)
    top = family === 5 ? 5 : 8
    s = w[2] - w[3]
    e[top] = s
    sumsum = 4 * w[1] - s
    for i in 3:N
      s += 2 * w[i]
      e[top + 2 - i] = s
      sumsum += s
    end
    e[family === 5 ? 6 : 1] = -sumsum
  elseif family === 6  # E7
    s = 0
    e[8] = 0
    for i in 7:-1:3
      s += w[i]
      e[i] = s
    end
    e[2] = s + w[1]
    e[1] = e[7] + e[6] + e[5] - e[4] - e[3] - e[2] - 2 * w[2]
  elseif family === 8  # F4
    e[4] = w[3]
    e[3] = e[4] + 2 * w[2]
    e[2] = e[3] + 2 * w[1]
    e[1] = -2 * w[4] - e[2] - e[3] - e[4]
  else  # G2
    e[3] = 0
    e[2] = w[2]
    e[1] = -w[1] - w[2]
  end
  return nothing
end

@inline function _e2w!(family::Int, w, e, N::Int)
  @inbounds if family === 1      # A
    for i in 1:N
      w[i] = e[i] - e[i + 1]
    end
  elseif family === 2  # B
    for i in 1:(N - 1)
      w[i] = (e[i] - e[i + 1]) ÷ 2
    end
    w[N] = e[N]
  elseif family === 3  # C
    for i in 1:(N - 1)
      w[i] = e[i] - e[i + 1]
    end
    w[N] = e[N]
  elseif family === 4  # D
    for i in 1:(N - 1)
      w[i] = (e[i] - e[i + 1]) ÷ 2
    end
    w[N] = w[N - 1] + e[N]
  elseif family === 5  # E6
    s = e[6]
    s += e[1]
    w[6] = (e[1] - e[2]) ÷ 2
    s += e[2]
    w[5] = (e[2] - e[3]) ÷ 2
    s += e[3]
    w[4] = (e[3] - e[4]) ÷ 2
    s += e[4]
    w[3] = (e[4] - e[5]) ÷ 2
    w[2] = w[3] + e[5]
    w[1] = (e[5] - s) ÷ 4
  elseif family === 6  # E7
    w[1] = e[2] - e[3]
    for i in 3:7
      w[i] = e[i] - e[i + 1]
    end
    w[2] = (e[8] + e[7] + e[6] + e[5] - e[4] - e[3] - e[2] - e[1]) ÷ 2
  elseif family === 7  # E8
    s = e[1]
    s += e[2]
    w[8] = (e[2] - e[3]) ÷ 2
    s += e[3]
    w[7] = (e[3] - e[4]) ÷ 2
    s += e[4]
    w[6] = (e[4] - e[5]) ÷ 2
    s += e[5]
    w[5] = (e[5] - e[6]) ÷ 2
    s += e[6]
    w[4] = (e[6] - e[7]) ÷ 2
    s += e[7]
    w[3] = (e[7] - e[8]) ÷ 2
    w[2] = w[3] + e[8]
    w[1] = (e[8] - s) ÷ 4
  elseif family === 8  # F4
    w[3] = e[4]
    w[2] = (e[3] - e[4]) ÷ 2
    w[1] = (e[2] - e[3]) ÷ 2
    w[4] = -(e[1] + e[2] + e[3] + e[4]) ÷ 2
  else              # G2
    w[2] = e[2] - e[3]
    w[1] = e[3] - w[2] - e[1]
  end
  return nothing
end

@inline function _nextperm!(w::AbstractVector{<:Integer}, N::Int)
  N <= 1 && return false
  # Find last ascent: rightmost i where w[i] < w[i+1]
  i = N - 1
  @inbounds while i >= 1 && w[i] >= w[i + 1]
    i -= 1
  end
  i < 1 && return false
  # Find rightmost j > i with w[j] > w[i]
  j = N
  @inbounds while w[i] >= w[j]
    j -= 1
  end
  # Swap w[i] and w[j]
  @inbounds w[i], w[j] = w[j], w[i]
  # Reverse suffix starting at i+1
  lo, hi = i + 1, N
  @inbounds while lo < hi
    w[lo], w[hi] = w[hi], w[lo]
    lo += 1
    hi -= 1
  end
  return true
end

@inline function _normalform!(
  w::AbstractVector{<:Integer}, N::Int, subtype::Symbol
)
  if subtype == :A
    sort!(@view(w[1:N]))
    @inbounds if w[1] != 0
      c = w[1]
      for i in 1:N
        w[i] -= c
      end
    end
  else
    parity = 0
    @inbounds for i in 1:N
      if w[i] < 0
        w[i] = -w[i]
        parity += 1
      end
    end
    sort!(@view(w[1:N]))
    @inbounds if subtype == :D && isodd(parity) && w[1] != 0
      w[1] = -w[1]
    end
  end
end

function _weyl_matrix_from(C::Matrix{Int}, word::Vector{<:Integer})
  R = size(C, 1)
  M = Matrix{Int}(_I, R, R)
  @inbounds for k in word
    for i in 1:R
      pairing = M[i, k]
      iszero(pairing) && continue
      for j in 1:R
        M[i, j] -= pairing * C[j, k]
      end
    end
  end
  return M
end

function _build_from_cox_and_X(
  R::Integer, cox_mat::Matrix{Int}, cox_order::Integer, X_mats::Vector{Matrix{Int}}
)
  all_reps = Matrix{Int}[]
  cur = Matrix{Int}(_I, R, R)
  for k in 0:(cox_order - 1)
    for X in X_mats
      push!(all_reps, cur * X)
    end
    if k < cox_order - 1
      cur = cur * cox_mat
    end
  end
  unique!(all_reps)
  return all_reps
end

function _coset_reps(dt::DynkinType)
  cached = @atomic :acquire dt.cosets
  cached === nothing || return cached
  reps = _build_coset_reps(only(dt.factors), dt.cartan)
  @atomic :release dt.cosets = reps
  return reps
end

function _build_coset_reps((c, N)::Factor, C::Matrix{Int})
  id = Matrix{Int}(_I, N, N)
  m(word) = _weyl_matrix_from(C, word)
  if c == 'E' && N == 6
    X = [id, m([2, 4, 3, 1]), m([1, 4, 5, 2, 4, 3, 1])]
    return _build_from_cox_and_X(6, m([6, 2, 5, 4, 3, 1]), 12, X)
  elseif c == 'E' && N == 7
    x1 = m([7, 6, 5, 4, 3, 2, 1, 5, 3, 4, 2])
    x2 = x1 * x1
    return _build_from_cox_and_X(7, m(collect(1:7)), 18, [id, x1, x2, x2 * x2 * x1])
  elseif c == 'E'
    x1 = m([7, 4, 3, 2, 4, 5, 6, 1, 3, 4, 5, 2, 4, 3, 1])
    x2 = m([8, 6, 7, 5, 6, 3, 4, 5, 2, 4, 3, 1])
    x1_2, x2_2 = x1 * x1, x2 * x2
    X = [id, x1, x1_2 * x1, x1_2 * x1_2, x2, x2_2, x2_2 * x2, x2_2 * x2_2, x2_2 * x2_2 * x2]
    return _build_from_cox_and_X(8, m([7, 5, 3, 2, 8, 6, 4, 1]), 15, X)
  elseif c == 'F'
    return _build_from_cox_and_X(4, m([1, 2, 3, 4]), 3, [id])
  elseif c == 'G'
    return _build_from_cox_and_X(2, m([1, 2]), 2, [id])
  end
  [id]
end

function _weylloop_setup(dt::DynkinType, v::AbstractVector{<:Integer})
  R = dt.rank
  family, subtype, ED, PS = _weylloop_params(only(dt.factors))
  alt_w = Vector{Int}(undef, R)
  suborbit_eps = Vector{Int}[]
  for rep in _coset_reps(dt)
    @inbounds for j in 1:R
      s = 0
      for i in 1:R
        s += v[i] * rep[i, j]
      end
      alt_w[j] = s
    end
    e_tmp = Vector{Int}(undef, ED)
    _w2e!(family, e_tmp, alt_w, R)
    _normalform!(e_tmp, PS, subtype)
    push!(suborbit_eps, e_tmp)
  end
  sort!(suborbit_eps)
  unique!(suborbit_eps)
  return suborbit_eps
end

Base.@constprop :none function _weylloop_suborbits!(
  action!::F, tmp_w, R::Int, suborbit_eps::Vector{Vector{Int}},
  family::Int, subtype::Symbol, PS::Int,
) where {F}
  inx = Vector{Int}(undef, PS)

  for e_rep in suborbit_eps
    w = copy(e_rep)  # mutable working copy

    if subtype === :A
      # ── Type A: permutations only ──────────────────────────────────
      @inbounds while true
        _e2w!(family, tmp_w, w, R)
        action!(tmp_w)
        _nextperm!(w, PS) || break
      end
    else
      # ── Types B/D: permutations + sign changes ────────────────────
      @inbounds alternate = (subtype === :D && w[1] != 0)

      @inbounds while true  # permutation loop
        # Build index of nonzero entries
        n_nonzero = 0
        for i in 1:PS
          if w[i] != 0
            n_nonzero += 1
            inx[n_nonzero] = i
          end
        end

        # Sign-change inner loop (Gray code, following LiE exactly)
        signcount = UInt(0)
        while true
          _e2w!(family, tmp_w, w, R)
          action!(tmp_w)

          # Generate next sign combination
          ii = 0  # 0-based index into inx
          bits = signcount
          signcount += 1
          if alternate
            w[1] = -w[1]
            ii += 1
          end
          while ii < n_nonzero && isodd(bits)
            bits >>= 1
            ii += 1
          end
          if ii >= n_nonzero
            # Done with sign combinations; restore last sign and break
            ii -= 1
            if ii >= 0
              w[inx[ii + 1]] = -w[inx[ii + 1]]
            end
            break
          end
          w[inx[ii + 1]] = -w[inx[ii + 1]]
        end

        # Generate next permutation
        # For type D with alternate, w[1] may be negative; temporarily fix
        minus = alternate && w[1] < 0
        if minus
          w[1] = -w[1]
        end
        has_next = _nextperm!(w, PS)
        if minus
          w[1] = -w[1]
        end
        has_next || break
      end
    end
  end
end

"""
    weylloop(action!, DT::DynkinType, v::AbstractVector{<:Integer})

Call `action!(w)` once for each weight `w` in the Weyl orbit of `v`,
where `v` and `w` are in the fundamental weight (ω) basis.

Uses LiE's ε-basis algorithm: converts to ε-coordinates where a classical
subgroup acts by permutations (type A) or permutations + sign changes
(types B/C/D), then enumerates orbits systematically via lexicographic
permutation generation and Gray-code sign flips — with no hash set or BFS.

For exceptional types, coset representatives W / W_classical are precomputed
as matrices.

The traversal is specialized only on the `action!` closure.

`action!` receives a mutable workspace vector; it must NOT hold a reference
to this vector across calls (copy if needed).
"""
function weylloop(action!::F, dt::DynkinType, v::AbstractVector{<:Integer}) where {F}
  tmp = Vector{Int}(undef, dt.rank)
  if is_simple(dt)
    family, subtype, _, PS = _weylloop_params(only(dt.factors))
    _weylloop_suborbits!(action!, tmp, dt.rank, _weylloop_setup(dt, v), family, subtype, PS)
    return nothing
  end
  offsets = cumsum([0; last.(dt.factors)])
  factor_orbits = [
    _factor_orbit(DynkinType(Factor[f]), v[(offsets[i] + 1):offsets[i + 1]]) for
    (i, f) in enumerate(dt.factors)
  ]
  _product_weylloop_recurse!(action!, tmp, factor_orbits, offsets, 1, length(factor_orbits))
  return nothing
end
function _factor_orbit(dt::DynkinType, v::AbstractVector{<:Integer})
  orbit = Vector{Int}[]
  weylloop(tmp -> push!(orbit, copy(tmp)), dt, v)
  return orbit
end

function _product_weylloop_recurse!(
  action!::F, tmp, factor_orbits, offsets, depth, n_factors
) where {F}
  if depth > n_factors
    action!(tmp)
    return nothing
  end
  r_f = offsets[depth + 1] - offsets[depth]
  for orb_pt in factor_orbits[depth]
    for j in 1:r_f
      tmp[offsets[depth] + j] = orb_pt[j]
    end
    _product_weylloop_recurse!(action!, tmp, factor_orbits, offsets, depth + 1, n_factors)
  end
end
