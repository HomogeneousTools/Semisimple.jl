# ═══════════════════════════════════════════════════════════════════════════════
#  CacheConfig — runtime & preferences-based cache management
# ═══════════════════════════════════════════════════════════════════════════════

"""
    _apply_cache_preferences!()

Read Preferences-based cache settings and resize caches accordingly.
Called from `__init__()` so that user preferences take effect on load.

Recognised preferences (set via `Preferences.set_preferences!`):

| Key                   | Type    | Default               |
|:----------------------|:--------|:----------------------|
| `cache_budget`        | `Int`   | 25% of RAM (≥256 MiB) |
| `dominant_frac`       | `Float64` | 0.30                |
| `tensor_frac`         | `Float64` | 0.40                |
| `sym_power_frac`      | `Float64` | 0.15                |
| `ext_power_frac`      | `Float64` | 0.15                |
"""
function _apply_cache_preferences!()
  return configure_caches!(;
    budget=@load_preference("cache_budget", _default_cache_budget()),
    dominant_frac=@load_preference("dominant_frac", _DEFAULT_DOMINANT_FRAC),
    tensor_frac=@load_preference("tensor_frac", _DEFAULT_TENSOR_FRAC),
    sym_power_frac=@load_preference("sym_power_frac", _DEFAULT_SYM_POWER_FRAC),
    ext_power_frac=@load_preference("ext_power_frac", _DEFAULT_EXT_POWER_FRAC),
  )
end

# The settings in effect, so that `configure_caches!` can change some and keep the rest.
const _cache_settings = Ref((
  budget=_default_cache_budget(),
  dominant_frac=_DEFAULT_DOMINANT_FRAC,
  tensor_frac=_DEFAULT_TENSOR_FRAC,
  sym_power_frac=_DEFAULT_SYM_POWER_FRAC,
  ext_power_frac=_DEFAULT_EXT_POWER_FRAC,
))

"""
    configure_caches!(; budget=nothing, dominant_frac=nothing, tensor_frac=nothing,
                        sym_power_frac=nothing, ext_power_frac=nothing)

Resize the LRU caches at runtime. Unspecified keyword arguments retain their
current values.  The `budget` is in **bytes** and controls the total memory
envelope; the four fraction arguments determine how it is divided among the
caches (they need not sum to 1 — each cache is sized independently as
`budget * frac`).

# Examples
```jldoctest
julia> using Semisimple

julia> configure_caches!(budget = 512 * 1024^2)  # 512 MiB total
```
"""
function configure_caches!(;
  budget::Union{Integer,Nothing}=nothing,
  dominant_frac::Union{Real,Nothing}=nothing,
  tensor_frac::Union{Real,Nothing}=nothing,
  sym_power_frac::Union{Real,Nothing}=nothing,
  ext_power_frac::Union{Real,Nothing}=nothing,
)
  old = _cache_settings[]
  b = Int(something(budget, old.budget))
  df = Float64(something(dominant_frac, old.dominant_frac))
  tf = Float64(something(tensor_frac, old.tensor_frac))
  sf = Float64(something(sym_power_frac, old.sym_power_frac))
  ef = Float64(something(ext_power_frac, old.ext_power_frac))

  LRUCache.resize!(_dominant_character_cache; maxsize=_cache_maxsize(b, df))
  LRUCache.resize!(_tensor_cache; maxsize=_cache_maxsize(b, tf))
  LRUCache.resize!(_symmetric_power_cache; maxsize=_cache_maxsize(b, sf))
  LRUCache.resize!(_exterior_power_cache; maxsize=_cache_maxsize(b, ef))
  _cache_settings[] = (
    budget=b, dominant_frac=df, tensor_frac=tf, sym_power_frac=sf, ext_power_frac=ef
  )
  return nothing
end

"""
    clear_caches!()

Empty every internal cache in Semisimple.jl (both bounded Dict caches and
LRU caches).

# Examples
```jldoctest
julia> using Semisimple

julia> ω1 = fundamental_weight(TypeA{2}, 1);

julia> tensor_product(ω1, ω1);  # populates caches

julia> clear_caches!()
```
"""
function clear_caches!()
  # Bounded singletons (Dict)
  empty!(_root_system_cache)
  empty!(_positive_roots_set_cache)
  empty!(_longest_element_cache)
  empty!(_coset_reps_cache)
  empty!(_dominant_character_type_cache)
  empty!(_weyl_dimension_data_cache)
  # LRU caches
  empty!(_dominant_character_cache)
  empty!(_tensor_cache)
  empty!(_symmetric_power_cache)
  empty!(_exterior_power_cache)
  return nothing
end

"""
    cache_info() -> NamedTuple

Return a snapshot of the current cache occupancy.  Each entry is a
`NamedTuple` with a field `length` (number of entries); for the bounded LRU
caches there is also `maxsize` (capacity in bytes).

# Examples
```jldoctest
julia> using Semisimple

julia> info = cache_info();

julia> info.tensor.length >= 0
true
```
"""
function cache_info()
  return (
    root_system=(length=length(_root_system_cache),),
    positive_roots_set=(length=length(_positive_roots_set_cache),),
    longest_element=(length=length(_longest_element_cache),),
    coset_reps=(length=length(_coset_reps_cache),),
    dominant_character_type=(length=length(_dominant_character_type_cache),),
    weyl_dimension_data=(length=length(_weyl_dimension_data_cache),),
    dominant_character=(
      length=length(_dominant_character_cache), maxsize=_dominant_character_cache.maxsize
    ),
    tensor=(length=length(_tensor_cache), maxsize=_tensor_cache.maxsize),
    symmetric_power=(
      length=length(_symmetric_power_cache), maxsize=_symmetric_power_cache.maxsize
    ),
    exterior_power=(
      length=length(_exterior_power_cache), maxsize=_exterior_power_cache.maxsize
    ),
  )
end
