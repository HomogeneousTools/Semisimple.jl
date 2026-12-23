"""
    weylloop(action!, ::Type{DT}, v::AbstractVector{<:Integer})

Call `action!(w)` once for each weight `w` in the Weyl orbit of `v`,
where `v` and `w` are in the fundamental weight (ω) basis.

The orbit is a tree, which is traversed depth first from the dominant weight:
the parent of a non-dominant `w` is ``s_j(w)``, for `j` the first negative
coordinate of `w`.  So every weight is reached exactly once, without storing the
weights already visited.

`action!` receives an `SVector`.  The order of the weights is unspecified.
"""
function weylloop(
  action!::F, ::Type{DT}, v::AbstractVector{<:Integer}
) where {F,DT<:DynkinType}
  R = rank(DT)
  dominant = conjugate_dominant_weight(WeightLatticeElem{DT,R}(SVector{R,Int}(v)))
  _weylloop!(action!, dominant.vec, cartan_matrix(DT))
  return nothing
end

# Compiled once per rank and `action!`, not once per Dynkin type: see the note
# on `@constprop :none` at `_dominant_character_kernel`.
Base.@constprop :none function _weylloop!(
  action!::F, w::SVector{R,Int}, C::SMatrix{R,R,Int}
) where {F,R}
  action!(w)
  @inbounds for j in 1:R
    w[j] > 0 || continue
    child = w - w[j] * C[:, j]
    # child[j] < 0, so w is its parent if and only if no earlier coordinate is
    # negative.
    is_child = true
    for i in 1:(j - 1)
      if child[i] < 0
        is_child = false
        break
      end
    end
    is_child && _weylloop!(action!, child, C)
  end
  return nothing
end
