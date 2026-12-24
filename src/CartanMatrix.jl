# Cartan matrices, computed once per Dynkin type and stored in the DynkinType.
# The accessors return copies, so that a caller cannot change the stored data.

export cartan_matrix, cartan_symmetrizer, cartan_bilinear_form, cartan_matrix_inverse
export omega_bilinear_form_scaled, cartan_determinant
export sub_dynkin_type, sub_dynkin_ordering, sub_dynkin_type_with_ordering

function _E8_cartan()
  # E8 Cartan matrix (Bourbaki labeling):
  #   1 - 3 - 4 - 5 - 6 - 7 - 8
  #           |
  #           2
  C = zeros(Int, 8, 8)
  for i in 1:8
    C[i, i] = 2
  end
  # edges: 1-3, 3-4, 4-5, 5-6, 6-7, 7-8, 2-4
  edges = [(1, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (2, 4)]
  for (a, b) in edges
    C[a, b] = -1
    C[b, a] = -1
  end
  return C
end

# A_n: 2 on the diagonal, -1 next to it
function _cartan_matrix_data_a(n::Int)
  C = zeros(Int, n, n)
  for i in 1:n
    C[i, i] = 2
  end
  for i in 1:(n - 1)
    C[i, i + 1] = -1
    C[i + 1, i] = -1
  end
  return C
end

# B_n: like A_n but C[n, n-1] = -2
function _cartan_matrix_data_b(n::Int)
  C = _cartan_matrix_data_a(n)
  C[n, n - 1] = -2
  return C
end

# C_n: like A_n but C[n-1, n] = -2
function _cartan_matrix_data_c(n::Int)
  C = _cartan_matrix_data_a(n)
  C[n - 1, n] = -2
  return C
end

# D_n: the path 1 - 2 - ... - (n-2), with n-1 and n both attached to n-2
function _cartan_matrix_data_d(n::Int)
  C = zeros(Int, n, n)
  for i in 1:n
    C[i, i] = 2
  end
  for i in 1:(n - 3)
    C[i, i + 1] = -1
    C[i + 1, i] = -1
  end
  C[n - 2, n - 1] = -1
  C[n - 1, n - 2] = -1
  C[n - 2, n] = -1
  C[n, n - 2] = -1
  return C
end

_cartan_block((c, n)::Factor) =
  if c == 'A'
    _cartan_matrix_data_a(n)
  elseif c == 'B'
    _cartan_matrix_data_b(n)
  elseif c == 'C'
    _cartan_matrix_data_c(n)
  elseif c == 'D'
    _cartan_matrix_data_d(n)
  elseif c == 'E'
    _E8_cartan()[1:n, 1:n]
  elseif c == 'F'
    [2 -1 0 0; -1 2 -1 0; 0 -2 2 -1; 0 0 -1 2]
  else
    [2 -3; -1 2]
  end

function _cartan_data(factors::Vector{Factor}, R::Int)
  if length(factors) == 1
    C = _cartan_block(only(factors))
    return C, _cartan_symmetrizer_from(C)
  end
  C = zeros(Int, R, R)
  d = Vector{Int}(undef, R)
  offset = 0
  for f in factors
    block = _cartan_block(f)
    indices = (offset + 1):(offset + last(f))
    C[indices, indices] = block
    d[indices] = _cartan_symmetrizer_from(block)
    offset += last(f)
  end
  return C, d
end

function _cartan_symmetrizer_from(C::Matrix{Int})
  N = size(C, 1)
  d = ones(Rational{Int}, N)
  visited = falses(N)
  queue = [1]
  visited[1] = true
  while !isempty(queue)
    i = popfirst!(queue)
    for j in 1:N
      if !visited[j] && C[i, j] != 0
        # d[i] * C[i,j] = d[j] * C[j,i]  =>  d[j] = d[i] * C[i,j] / C[j,i]
        d[j] = d[i] * C[i, j]//C[j, i]
        d[j] > 0 || error("Cartan symmetrizer must stay positive for finite Dynkin types")
        visited[j] = true
        push!(queue, j)
      end
    end
  end
  # Scale to positive integers with minimum 1
  lcm_den = lcm(denominator.(d)...)
  d_int = Int.(d .* lcm_den)
  g = gcd(d_int...)
  d_int .= d_int .÷ g
  return d_int
end

"""
    cartan_matrix(DT::DynkinType) -> Matrix{Int}

Return the Cartan matrix ``(\\langle α_i^\\vee, α_j \\rangle)_{i,j}`` of `DT`, with the
simple roots in Bourbaki order. It is block-diagonal for a product of simple types.

# Examples
```jldoctest
julia> using Semisimple

julia> cartan_matrix(TypeA(2)) == [2 -1; -1 2]
true

julia> cartan_matrix(TypeG2) == [2 -3; -1 2]
true
```
"""
cartan_matrix(dt::DynkinType) = copy(dt.cartan)

"""
    cartan_symmetrizer(DT::DynkinType) -> Vector{Int}

Return the symmetrizer `d` such that `diag(d) * C` is symmetric, where `C` is
the Cartan matrix of `DT`. Entries are positive integers with gcd 1.

# Examples
```jldoctest
julia> using Semisimple

julia> cartan_symmetrizer(TypeB(3)) == [2, 2, 1]
true

julia> cartan_symmetrizer(TypeG2) == [1, 3]
true
```
"""
cartan_symmetrizer(dt::DynkinType) = copy(dt.symmetrizer)
"""
    cartan_bilinear_form(DT::DynkinType) -> Matrix{Int}

Return the symmetrized Cartan matrix `diag(d) * C`, which is a symmetric
positive-definite matrix defining the inner product on the root space.

# Examples
```jldoctest
julia> using Semisimple

julia> cartan_bilinear_form(TypeB(2))
2×2 Matrix{Int64}:
  4  -2
 -2   2
```
"""
cartan_bilinear_form(dt::DynkinType) = copy(dt.bilinear)
"""
    cartan_matrix_inverse(DT::DynkinType) -> Matrix{Rational{Int}}

Return the inverse of the Cartan matrix over the rationals.

# Examples
```jldoctest
julia> using Semisimple

julia> cartan_matrix_inverse(TypeA(2))
2×2 Matrix{Rational{Int64}}:
 2//3  1//3
 1//3  2//3
```
"""
cartan_matrix_inverse(dt::DynkinType) = copy(dt.cartan_inv)
"""
    omega_bilinear_form_scaled(DT::DynkinType) -> Tuple{Int, Matrix{Int}}

Return ``(S, B_{\\omega,S})`` where
``B_{\\omega,S} = S (C^{-1})^{\\mathsf T} B C^{-1}``
is the bilinear form
in the fundamental weight basis, scaled by the smallest positive integer `S`
that makes all entries integral.

# Examples
```jldoctest
julia> using Semisimple

julia> first(omega_bilinear_form_scaled(TypeA(2)))
3
```
"""
omega_bilinear_form_scaled(dt::DynkinType) = (dt.omega_scale, copy(dt.omega_form))

_cartan_det((c, n)::Factor) =
  if c == 'A'
    n + 1
  elseif c == 'B' || c == 'C'
    2
  elseif c == 'D'
    4
  elseif c == 'E'
    9 - n
  else
    1
  end
"""
    cartan_determinant(DT::DynkinType) -> Int

Compute the determinant of the Cartan matrix of the Dynkin type `DT`.

For semisimple Lie algebras, this determinant equals the **connection index**,
which measures the index of the root lattice in the weight lattice.

It is based on hardcoded values for simple types.

# Examples
```jldoctest
julia> using Semisimple

julia> cartan_determinant(TypeA(3))
4

julia> cartan_determinant(TypeB(3))
2

julia> cartan_determinant(TypeG2)
1
```
"""
cartan_determinant(dt::DynkinType) = prod(_cartan_det, dt.factors)

function _classify_cartan_matrix(C::AbstractMatrix{<:Integer})
  rk = size(C, 1)
  size(C, 1) == size(C, 2) || throw(
    ArgumentError("Cartan matrix must be square, got $(size(C, 1))×$(size(C, 2))")
  )

  type = Factor[]
  ord = sizehint!(Int[], rk)

  # Build adjacency list
  adj = [[j for j in 1:rk if i != j && C[i, j] != 0] for i in 1:rk]

  done = falses(rk)

  for v0 in 1:rk
    done[v0] && continue

    # ── Rank 1: isolated node ─────────────────────────────────────────
    if isempty(adj[v0])
      push!(type, ('A', 1))
      push!(ord, v0)
      done[v0] = true
      continue
    end

    # ── Rank 2: pair of nodes ─────────────────────────────────────────
    if length(adj[v0]) == 1 && length(adj[only(adj[v0])]) == 1
      v1 = only(adj[v0])
      bond = C[v0, v1] * C[v1, v0]
      if bond == 1
        push!(type, ('A', 2))
        push!(ord, v0, v1)
      elseif C[v0, v1] == -2
        # v0 is the short-root side → C_2 convention
        push!(type, ('C', 2))
        push!(ord, v0, v1)
      elseif C[v1, v0] == -2
        push!(type, ('B', 2))
        push!(ord, v0, v1)
      elseif C[v0, v1] == -3
        push!(type, ('G', 2))
        push!(ord, v0, v1)
      elseif C[v1, v0] == -3
        push!(type, ('G', 2))
        push!(ord, v1, v0)
      else
        error("Could not identify rank-2 Cartan matrix component")
      end
      done[v0] = true
      done[v1] = true
      continue
    end

    # ── Rank > 2: DFS to find the whole component ────────────────────
    comp = [v0]
    todo = [v0]
    done[v0] = true
    while !isempty(todo)
      v = pop!(todo)
      for w in adj[v]
        if !done[w]
          push!(comp, w)
          push!(todo, w)
          done[w] = true
        end
      end
    end
    sort!(comp)
    len_comp = length(comp)

    # Find degree-3 node (branching → D or E)
    deg3 = findfirst(v -> length(adj[v]) == 3, comp)

    if isnothing(deg3)
      # ── Path graph: A, B, C, or F ─────────────────────────────────
      # Find the start of the path (a leaf with simply-laced left neighbor)
      start = 0
      for v1 in filter(v -> length(adj[v]) == 1, comp)
        v2 = only(adj[v1])
        C[v1, v2] * C[v2, v1] == 1 || continue   # skip right end of B/C
        if len_comp == 4
          v3 = only(filter(!=(v1), adj[v2]))
          C[v2, v3] == -1 || continue               # skip right end of F
        end
        start = v1
        break
      end
      @assert start != 0 "Could not find start of path in component $comp"

      # Trace the path
      path = [start, only(adj[start])]
      for _ in 1:(len_comp - 2)
        push!(path, only(filter(!=(path[end - 1]), adj[path[end]])))
      end

      # Determine type from last edge
      if len_comp == 4 && C[path[3], path[2]] == -2
        push!(type, ('F', 4))
      elseif C[path[end - 1], path[end]] == -2
        push!(type, ('C', len_comp))
      elseif C[path[end], path[end - 1]] == -2
        push!(type, ('B', len_comp))
      else
        push!(type, ('A', len_comp))
      end
      append!(ord, path)
    else
      # ── Branching: D or E ──────────────────────────────────────────
      v_deg3 = comp[deg3]

      # Find the three paths from the branch node
      paths = [[v_deg3, v_n] for v_n in adj[v_deg3]]
      for path in paths
        while length(adj[path[end]]) == 2
          push!(path, only(filter(!=(path[end - 1]), adj[path[end]])))
        end
        popfirst!(path)  # remove the branch node itself
      end
      sort!(paths; by=length)

      @assert sum(length, paths) + 1 == len_comp

      if length(paths[2]) == 1
        # ── D type: two short arms of length 1 ──────────────────────
        push!(type, ('D', len_comp))
        if len_comp == 4
          push!(ord, only(paths[1]), v_deg3, only(paths[2]), only(paths[3]))
        else
          append!(ord, reverse!(paths[3]))
          push!(ord, v_deg3, only(paths[1]), only(paths[2]))
        end
      elseif length(paths[2]) == 2
        # ── E type: arms of length 1, 2, and 2/3/4 ─────────────────
        push!(type, ('E', len_comp))
        push!(ord, paths[2][2], only(paths[1]), paths[2][1], v_deg3)
        append!(ord, paths[3])
      else
        error("Could not identify branching Cartan matrix of rank $len_comp")
      end
    end
  end

  return type, ord
end

"""
    sub_dynkin_type_with_ordering(DT, vertices) -> DynkinType, Vector{Int}

The Dynkin type of the sub-diagram of `DT` induced on `vertices`, together with `vertices`
reordered so that the `i`-th entry is the vertex of `DT` playing the role of the `i`-th
simple root of that type.

`DT` is a [`DynkinType`](@ref), and `vertices` are
numbered à la Bourbaki.  Both return values are needed whenever data indexed by the
sub-diagram has to be transported to or from the ambient diagram; use
[`sub_dynkin_type`](@ref) or [`sub_dynkin_ordering`](@ref) when only one of the two is
wanted.

The sub-diagram induced on the unmarked simple roots of a parabolic subgroup
``\\mathrm{P} \\subseteq \\mathrm{G}`` is the Dynkin diagram of the semisimple part
``[\\mathrm{L}, \\mathrm{L}]`` of its Levi factor, which is the main use of this function.

# Examples
```jldoctest
julia> using Semisimple

julia> sub_dynkin_type_with_ordering(TypeA(5), [2, 3, 4, 5])
(A4, [2, 3, 4, 5])
```

Type ``\\mathrm{A}`` needs no reordering, but ``\\mathrm{D}`` does: removing the first
vertex of ``\\mathrm{D}_4`` leaves an ``\\mathrm{A}_3`` whose middle vertex is the former
branch vertex.

```jldoctest
julia> using Semisimple

julia> sub_dynkin_type_with_ordering(TypeD(4), [2, 3, 4])
(A3, [3, 2, 4])
```
"""
function sub_dynkin_type_with_ordering(dt::DynkinType, vertices)
  nodes = collect(Int, vertices)
  isempty(nodes) && throw(ArgumentError("the vertex set needs to be non-empty"))
  allunique(nodes) || throw(ArgumentError("repeated vertex in $vertices"))
  all(node -> 1 <= node <= rank(dt), nodes) ||
    throw(ArgumentError("vertex out of range for $dt"))
  described, ordering = _classify_cartan_matrix(dt.cartan[nodes, nodes])
  DynkinType(described), nodes[ordering]
end
"""
    sub_dynkin_type(DT, vertices) -> DynkinType

The Dynkin type of the sub-diagram of `DT` induced on `vertices`, numbered à la Bourbaki.

Saves the caller from assembling the sub-Cartan matrix by hand.  See
[`sub_dynkin_type_with_ordering`](@ref) for how the vertices of the sub-diagram sit inside
the ambient one.

# Examples
```jldoctest
julia> using Semisimple

julia> sub_dynkin_type(TypeA(5), [2, 3, 4, 5])
A4

julia> sub_dynkin_type(TypeA(5), [1, 2, 4, 5])
A2 × A2
```

The classical Levi factors of ``\\mathrm{E}_8``:

```jldoctest
julia> using Semisimple

julia> sub_dynkin_type(TypeE(8), [1, 2, 3, 4, 5, 6, 7])
E7

julia> sub_dynkin_type(TypeE(8), [2, 3, 4, 5, 6, 7, 8])
D7

julia> sub_dynkin_type(TypeE(8), [1, 3, 4, 5, 6, 7, 8])
A7
```
"""
sub_dynkin_type(dt::DynkinType, vertices) =
  first(sub_dynkin_type_with_ordering(dt, vertices))
"""
    sub_dynkin_ordering(DT, vertices) -> Vector{Int}

`vertices` reordered so that the `i`-th entry is the vertex of `DT` playing the role of the
`i`-th simple root of [`sub_dynkin_type`](@ref).

# Examples
```jldoctest
julia> using Semisimple

julia> sub_dynkin_ordering(TypeD(4), [2, 3, 4])
3-element Vector{Int64}:
 3
 2
 4
```
"""
sub_dynkin_ordering(dt::DynkinType, vertices) =
  last(sub_dynkin_type_with_ordering(dt, vertices))

# Needs the Cartan builders above, so these two constants live here.
"""
    TypeF4

Exceptional Dynkin type ``\\mathrm{F}_4``.

# Examples
```jldoctest
julia> using Semisimple

julia> rank(TypeF4)
4
```
"""
const TypeF4 = DynkinType(Factor[('F', 4)])

"""
    TypeG2

Exceptional Dynkin type ``\\mathrm{G}_2``.

# Examples
```jldoctest
julia> using Semisimple

julia> rank(TypeG2)
2
```
"""
const TypeG2 = DynkinType(Factor[('G', 2)])
