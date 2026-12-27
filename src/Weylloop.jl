"""
    weylloop(action!, DT::DynkinType, v::AbstractVector{<:Integer})

Call `action!(w)` once for each weight `w` in the Weyl orbit of `v`,
where `v` and `w` are in the fundamental weight (ω) basis.

The orbit is a tree, which is traversed depth first from the dominant weight:
the parent of a non-dominant `w` is ``s_j(w)``, for `j` the first negative
coordinate of `w`.  So every weight is reached exactly once, without storing the
weights already visited.

`action!` receives the workspace of the traversal: it must not modify this vector,
and has to copy it to keep it.  The order of the weights is unspecified.
"""
function weylloop(action!::F, dt::DynkinType, v::AbstractVector{<:Integer}) where {F}
  w = Vector{Int}(v)
  _fold_dominant!(w, dt.cartan, dt.rank)
  _weylloop!(action!, w, dt.cartan)
  return nothing
end

function _weylloop!(action!::F, w::Vector{Int}, C::Matrix{Int}) where {F}
  action!(w)
  R = length(w)
  @inbounds for j in 1:R
    pairing = w[j]
    pairing > 0 || continue
    # The child s_j(w) is negative at j, so w is its parent if and only if no
    # earlier coordinate is negative.
    is_child = true
    for i in 1:(j - 1)
      if w[i] < pairing * C[i, j]
        is_child = false
        break
      end
    end
    is_child || continue
    for i in 1:R
      w[i] -= pairing * C[i, j]
    end
    _weylloop!(action!, w, C)
    for i in 1:R   # reflect back
      w[i] += pairing * C[i, j]
    end
  end
  return nothing
end
