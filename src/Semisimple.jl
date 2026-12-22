# ═══════════════════════════════════════════════════════════════════════════════
#  Semisimple.jl — computations with semisimple Lie algebras
# ═══════════════════════════════════════════════════════════════════════════════

"""
    Semisimple

Julia package for computations with semisimple Lie algebras over ℂ.

Provides root systems, Weyl groups, and weight-lattice arithmetic for all
classical and exceptional Dynkin types (A, B, C, D, E₆, E₇, E₈, F₄, G₂)
as well as their direct products.

See the [online documentation](https://homogeneous.tools/Semisimple.jl/) for
usage examples and mathematical background.
"""
module Semisimple

using LRUCache
using PrecompileTools
using Preferences
using LinearAlgebra: I as _I

# ─── Cache budget (computed before any cache is created) ─────────────────────

const _MIN_CACHE_BUDGET = 256 * 1024^2  # 256 MiB floor

_default_cache_budget() = max(div(Int(Sys.total_memory()), 4), _MIN_CACHE_BUDGET)

const _DEFAULT_DOMINANT_FRAC = 0.30
const _DEFAULT_TENSOR_FRAC = 0.40
const _DEFAULT_SYM_POWER_FRAC = 0.15
const _DEFAULT_EXT_POWER_FRAC = 0.15

_cache_maxsize(budget::Int, fraction::Float64) = max(1, round(Int, budget * fraction))

# ─── Compact display toggle ──────────────────────────────────────────────────
# Governs the default show format for WeightLatticeElem and RootSpaceElem.
# When true, show always uses the coordinate form "DT[c₁,c₂,…]" regardless of
# the IOContext.  Per-call override is still possible via IOContext(:compact).
const _compact_display = Ref{Bool}(false)

# ─── Dynkin types ────────────────────────────────────────────────────────────
include("DynkinTypes.jl")

# ─── Cartan matrices ─────────────────────────────────────────────────────────
include("CartanMatrix.jl")

# ─── Root systems ───────────────────────────────────────────────────────────
include("RootSystem.jl")

# ─── Weight lattice ─────────────────────────────────────────────────────────
include("WeightLattice.jl")

# ─── Weyl groups ────────────────────────────────────────────────────────────
include("WeylGroup.jl")

# ─── Weylloop — systematic Weyl orbit traversal (LiE-style) ────────────────
include("Weylloop.jl")

# ─── Characters and representation ring ─────────────────────────────────────
include("Characters.jl")

# ─── Cache configuration (Preferences + runtime API) ────────────────────────
include("CacheConfig.jl")

# ─── Cache management ───────────────────────────────────────────────────────

"""
    clear_all_caches!()

Clear all internal caches used by Semisimple.jl.  Alias for `clear_caches!`.

# Examples
```jldoctest
julia> using Semisimple

julia> clear_all_caches!()
```
"""
clear_all_caches!() = clear_caches!()

export clear_all_caches!, clear_caches!, configure_caches!, cache_info

# ─── Compact display ─────────────────────────────────────────────────────────

"""
    compact_display!(val::Bool = true)

Set the global compact-display mode for [`WeightLatticeElem`](@ref) and
[`RootSpaceElem`](@ref).

When `true`, every call to `show` on these types prints the coordinate form
`DT[c₁,c₂,…]` (e.g. `A3[1,0,0]` for ω₁ in type A₃) regardless of the
`IOContext`.  When `false` (the default), the standard symbolic form is used
(`ω1`, `α1 + α2`, etc.).

The per-call `IOContext(:compact => true)` override always takes precedence.

# Examples
```jldoctest compact
julia> using Semisimple

julia> ω1 = fundamental_weight(TypeA(3), 1);

julia> compact_display!(true)
true

julia> ω1
A3[1,0,0]

julia> fundamental_weights(TypeA(3))
3-element Vector{WeightLatticeElem}:
 A3[1,0,0]
 A3[0,1,0]
 A3[0,0,1]

julia> compact_display!(false)
false

julia> ω1
ω1
```
"""
function compact_display!(val::Bool=true)
  _compact_display[] = val
end

export compact_display!

# ─── Precompilation ─────────────────────────────────────────────────────────
# No method is specialized on a Dynkin type or a rank, so running every
# operation once, for a type A, a non-simply laced and a product type, covers all types.
#
# Opt out (e.g. for development or CI) via
#   Preferences.set_preferences!(Semisimple, "precompile_workload" => false)

function _workload(DT::DynkinType)
  cartan_matrix(DT);
  cartan_symmetrizer(DT);
  cartan_bilinear_form(DT);
  cartan_matrix_inverse(DT)
  RootSystem(DT)
  ω₁ = fundamental_weight(DT, 1)
  degree(DT, ω₁)
  for w in (ω₁, -ω₁)
    conjugate_dominant_weight(w)
    conjugate_dominant_weight_with_length(w)
  end
  weyl_orbit(DT, ω₁)
  simple_root(RootSystem(DT), 1) * gen(weyl_group(DT), 1)
  ω₁ * gen(weyl_group(DT), 1)
  freudenthal_formula(ω₁)
  dot_reduce(ω₁)
  tensor_product(ω₁, ω₁)
  dual(ω₁)
  symmetric_power(ω₁, 2)
  exterior_power(ω₁, 2)
  return nothing
end

const _should_precompile_workload = @load_preference("precompile_workload", true)

if _should_precompile_workload
  @compile_workload begin
    for DT in (TypeA(2), TypeB(2), ProductDynkinType(TypeA(1), TypeA(1)))
      _workload(DT)
    end
    # Keep runtime cache state out of the shipped image; everything is
    # rebuilt lazily (and cheaply) on first use.
    clear_caches!()
  end
end

# ─── Startup banner ────────────────────────────────────────────────────────

# COV_EXCL_START
function _print_banner()
  v = pkgversion(@__MODULE__)
  version_str = v === nothing ? "dev" : string(v)

  println()
  println("▄▖     ▘  ▘     ▜      ▘▜ │ semisimple Lie algebras: root systems,")
  println("▚ █▌▛▛▌▌▛▘▌▛▛▌▛▌▐ █▌   ▌▐ │ Weyl groups, weight lattices")
  println("▄▌▙▖▌▌▌▌▄▌▌▌▌▌▙▌▐▖▙▖▗  ▌▐▖│ Docs:    https://homogeneous.tools/Semisimple.jl")
  println("              ▌       ▙▌  │ Version: ", version_str)
  println()
end
# COV_EXCL_STOP

function __init__()
  _apply_cache_preferences!()
  show_banner = @load_preference("show_banner", true)
  if show_banner && isinteractive() && !haskey(ENV, "CI") && displaysize(stdout)[2] >= 60
    # COV_EXCL_START
    _print_banner()
    # COV_EXCL_STOP
  end
  return nothing
end

end # module
