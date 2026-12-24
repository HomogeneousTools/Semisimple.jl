# Implementation details

This page covers performance considerations, caching mechanisms, precompilation,
and other implementation details of Semisimple.jl.

## Caching

Semisimple.jl uses several internal caches to avoid recomputing expensive results. Understanding
these caches is important for benchmarking and memory management.

### Available caches

Data that depends only on the Dynkin type (root system, longest element, coset
representatives, Freudenthal intermediates, Weyl dimension data) is computed on
first use and stored in the [`DynkinType`](@ref) itself. Results that depend on
weights are kept in four bounded `LRU` caches (from
[LRUCache.jl](https://github.com/JuliaCollections/LRUCache.jl)) whose total
memory budget is configurable at runtime via [`configure_caches!`](@ref).

| Cache | Variable | Type | Purpose |
|-------|----------|------|--------|
| Dominant character | `Semisimple._dominant_character_cache` | `LRU` | Dominant weight multiplicities from Freudenthal's formula |
| Tensor product | `Semisimple._tensor_cache` | `LRU` | Tensor product decompositions |
| Symmetric power | `Semisimple._symmetric_power_cache` | `LRU` | Symmetric power decompositions |
| Exterior power | `Semisimple._exterior_power_cache` | `LRU` | Exterior power decompositions |

Data stored in a Dynkin type persists for the lifetime of the Julia session, or
until [`clear_caches!`](@ref) is called.  The four `LRU` caches have a configurable memory budget (default:
25 % of system RAM, minimum 256 MiB) and automatically evict least-recently-used
entries when the budget is exceeded.

!!! note "Why the dominant character cache matters"
    The dominant character cache is the main performance lever for downstream
    operations. Tensor products, symmetric/exterior powers, and plethysms call
    [`dominant_character`](@ref) repeatedly for the same highest weights.

### Inspecting caches

Use [`cache_info`](@ref) to get a snapshot of cache occupancy:

```julia
using Semisimple

# Snapshot before any work
info = cache_info()
println("Tensor cache: ", info.tensor.length, " entries (max ", info.tensor.maxsize, " bytes)")

# Populate some caches by doing computations
ω₁ = fundamental_weight(TypeE(8), 1)
freudenthal_formula(ω₁)
tensor_product(ω₁, ω₁)

# Snapshot after
info = cache_info()
println("Dominant character cache: ", info.dominant_character.length, " entries")
println("Tensor cache: ", info.tensor.length, " entries")
```

### Clearing caches

Use [`clear_caches!`](@ref) to
empty every cache at once:

```julia
using Semisimple

# Do some computations
ω₁ = fundamental_weight(TypeA(2), 1)
tensor_product(ω₁, ω₁)
freudenthal_formula(ω₁)
symmetric_power(ω₁, 3)

# Clear everything
clear_caches!()
```

This is particularly useful for:
- **Benchmarking cold-start performance** — measure how long operations take without cached results
- **Memory management** — free memory after large computations (e.g., after computing many E₈ tensor products)
- **Reproducible testing** — ensure tests start from a clean state

Individual cache variables have underscored names and are internal
implementation details. Prefer the public [`clear_caches!`](@ref) and
[`configure_caches!`](@ref) APIs.

### Configuring cache budgets

Use [`configure_caches!`](@ref) to resize the LRU caches at runtime.  The
`budget` (in bytes) controls the total memory envelope; the four fraction
arguments determine how it is divided:

```julia
using Semisimple

# Give caches 512 MiB total
configure_caches!(budget = 512 * 1024^2)

# Custom split: 50 % tensor, 30 % dominant, 10 % each for Sym/⋀
configure_caches!(
  budget = 512 * 1024^2,
  dominant_frac = 0.30,
  tensor_frac = 0.50,
  sym_power_frac = 0.10,
  ext_power_frac = 0.10,
)
```

Default fractions: dominant 30 %, tensor 40 %, symmetric 15 %, exterior 15 %.
The default total budget is 25 % of system RAM (minimum 256 MiB).  These
defaults can also be set persistently via Julia's `Preferences.jl`
(keys: `cache_budget`, `dominant_frac`, `tensor_frac`, `sym_power_frac`,
`ext_power_frac`).

### Cache invalidation

Caches are **never invalidated by code changes** — all cached functions are
pure (same inputs always produce same outputs).  However, cached entries can
disappear in three ways:

- You explicitly clear a cache (via [`clear_caches!`](@ref) or `empty!(...)`)
- An LRU cache evicts least-recently-used entries when its memory budget is exceeded
- Your Julia session ends

Automatic eviction only affects the four bounded LRU caches.  Data stored in a
Dynkin type persists until cleared or session end.

This design is safe because:
- No function of the package modifies a weight, a root or the data of a Dynkin type
- All cached functions are pure — re-computing an evicted entry always gives the same result

!!! warning "Do not modify returned arrays"
    [`coefficients`](@ref), [`cartan_matrix`](@ref) and the other accessors return
    the stored array, not a copy. Modifying it changes the weight, the Dynkin type
    or a cached result for the rest of the session.

## Precompilation

Semisimple.jl precompiles many commonly-used methods to reduce first-call latency. When you
load the package with `using Semisimple`, the precompilation work has already been done.

### What gets precompiled

A Dynkin type is an ordinary value, so no method is specialized on it or on its
rank. Running every operation once therefore covers all types, including products
and types of large rank. The workload runs the following operations for `A2`, `B2`
and `A1 × A1`:

- `cartan_matrix`, `cartan_symmetrizer`, `cartan_bilinear_form`, `cartan_matrix_inverse`
- `RootSystem`, `degree` and `weyl_orbit`
- `conjugate_dominant_weight` and `conjugate_dominant_weight_with_length`
- Weyl group actions (`*` operator for roots and weights with Weyl elements)
- `freudenthal_formula`, `dot_reduce` and `tensor_product`
- `dual`, `symmetric_power` and `exterior_power`

To skip the precompile workload entirely (e.g. during development or in CI
jobs that never call into the numeric routines), set the package preference:

```julia
using Preferences, Semisimple
set_preferences!(Semisimple, "precompile_workload" => false)
```

The package then precompiles in a couple of seconds; all functionality
remains available, with compilation happening lazily at first use.

### Why precompilation matters

Without precompilation, the first call to a method triggers just-in-time (JIT) compilation,
which can take hundreds of milliseconds. With precompilation, these methods are ready to use
immediately:

```julia
using Semisimple

# First call is fast due to precompilation
@time degree(fundamental_weight(TypeE(8), 1))  # ~0.001s

# Without precompilation, this would take ~0.5s for the first call
```

## Performance characteristics

### Data of a Dynkin type

The rank, the Cartan matrix, its inverse, the symmetrizer and the bilinear forms are
computed when a Dynkin type is first constructed. Types are interned, so constructing
`TypeE(8)` again returns the same object. The root system and the other larger tables
are computed on first use.

### Memory usage

| Operation | Memory Footprint | Notes |
|-----------|-----------------|-------|
| `RootSystem(TypeE(8))` | ~35 KB | Stored in the Dynkin type |
| `WeightLatticeElem` | ~40 + 8R bytes | R = rank; stored as `Vector{Int}` |
| `WeylGroupElem` | ~40 + L bytes | Word stored as `Vector{UInt8}`; L = word length |
| `WeylCharacter` | 25 bytes per slot, and a weight per term | A `Dict` with at least 16 slots, at most two thirds of them filled |
| `freudenthal_formula` (E₈ adjoint) | ~45 KB | 241 weights; only the 2 dominant ones are cached |

For large-scale computations (e.g., thousands of E₈ tensor products), the
character-related LRU caches will automatically evict old entries once their
memory budget is reached.  Use [`configure_caches!`](@ref) to increase the
budget, or [`clear_caches!`](@ref) to free memory immediately.

### Asymptotic complexity

| Operation | Time Complexity | Notes |
|-----------|----------------|-------|
| `degree(λ)` | O(N·R) | N = number of positive roots, R = rank |
| `dominant_character(λ)` | O(M·N·ℓ) foldings | M = number of dominant weights, ℓ = length of the root strings |
| `freudenthal_formula(λ)` | O(n·R) | n = number of weights, after `dominant_character(λ)` |
| `tensor_product(λ, μ)` (BK) | O(n) foldings | n = number of weights of the smaller representation |
| `tensor_product(λ, μ)` (LR, Type A) | output-dependent | at least the number of irreducible summands, with multiplicity |
| `symmetric_power(λ, k)` | O(k²·T) | T = cost of one product ``ψ^r(\mathrm{V}) \otimes \mathrm{Sym}^j(\mathrm{V})`` |
| `weyl_orbit(λ)` | O(W·R) | W = orbit size ≤ Weyl order |

A *folding* moves a weight to the dominant chamber, with at most N reflections of cost O(R).

For reproducible performance measurements, see the benchmark scripts in
`benchmark/`.

## Type stability

Semisimple.jl is designed for **type stability**:

```julia
using Semisimple

ω₁ = fundamental_weight(TypeE(8), 1)
typeof(ω₁)  # WeightLatticeElem

ch = freudenthal_formula(ω₁)
typeof(ch)  # Dict{Vector{Int64}, BigInt}

result = tensor_product(ω₁, ω₁)
typeof(result)  # WeylCharacter
```

The types do not depend on the Dynkin type, so containers of weights of different
Dynkin types are concretely typed as well.
There are **no type instabilities** in hot paths.

## Numerical precision

All computations use **exact integer arithmetic** — there are no floating-point operations:

- Weights are `Vector{Int}` — exact integer vectors
- Irreducible multiplicities in a `WeylCharacter` are `Int`; weight
  multiplicities from the Freudenthal recursion are `BigInt` (they can exceed
  `typemax(Int64)` for large representations)
- Dimensions are computed exactly (the Weyl dimension formula works in `BigInt`)
- Inner products use scaled integer forms to avoid division

This means:
- **No rounding** — there are no numerical stability concerns
- **No size limit on dimensions and weight multiplicities** — they are `BigInt`
  throughout; the coordinates of weights and the irreducible multiplicities in a
  `WeylCharacter` do have to fit in an `Int`

Example: the irreducible representation of E₈ with highest weight ρ has
dimension ``2^{120}``, far beyond `typemax(Int64) ≈ 9.2 × 10^{18}`:

```jldoctest
julia> using Semisimple

julia> ρ = weyl_vector(TypeE(8));

julia> degree(ρ)
1329227995784915872903807060280344576

julia> degree(ρ) == big(2)^120
true
```

## Thread safety

!!! warning "Cache thread-safety guarantees are limited"
    Interning of Dynkin types is protected by a lock, and the data stored in a
    Dynkin type is published atomically: at worst two threads compute the same
    data twice. The bounded `LRU` character
    caches are internally locked by LRUCache.jl, so concurrent cache-populating
    calls such as [`dominant_character`](@ref) or [`tensor_product`](@ref)
    cannot corrupt them; at worst two threads compute the same uncached entry
    twice. Cached results are returned as copies, so mutating one does not
    affect later calls.

    **Safe:** Using Semisimple.jl from a single thread (the default)

    **Safe:** Read-only operations from multiple threads after warming up caches

    **Unsafe:** Calling [`clear_caches!`](@ref) or [`configure_caches!`](@ref)
    while other threads are computing

The recommended pattern for parallel computation remains: populate caches in a
single-threaded warm-up phase, then perform read-only operations in parallel.

## Comparison with LiE

Semisimple.jl reimplements many algorithms from the [LiE computer algebra system](http://wwwmathlabo.univ-poitiers.fr/~maavl/LiE/).
Key differences:

| Aspect | LiE (C) | Semisimple.jl (Julia) |
|--------|---------|----------------|
| **Language** | C (CWEB literate programming) | Julia (pure Julia) |
| **Type system** | Runtime `group` structs | Runtime `DynkinType` values |
| **Cartan matrices** | Runtime matrix allocation | Stored in the `DynkinType` |
| **Caching** | Permanent "long-life" objects | Bounded `LRU` caches + data stored in the `DynkinType` |
| **Hot performance** | Fast (compiled C) | Fast (JIT-compiled, with caching) |
| **Cold performance** | Instant (no compilation) | Slow first call (JIT overhead) |

For hot operations (cached, precompiled), Semisimple.jl matches or exceeds LiE's performance.
For cold operations, LiE is faster due to no JIT compilation delay.

## Implementation philosophy

Semisimple.jl follows these design principles:

1. **Dynkin types are values** — Every method is compiled once, for all Dynkin types
2. **Data lives in the Dynkin type** — Cartan data is computed on construction, root
   systems and Weyl dimension data on first use
3. **Caching** — Trade memory for speed by memoizing expensive computations
4. **Minimal dependencies** — LRUCache.jl, PrecompileTools.jl, Preferences.jl, and LinearAlgebra (stdlib)
5. **Pure Julia** — No C/Fortran, enabling introspection and compilation to other targets

### Weyl orbit traversal

Weyl orbits are computed by the code in `src/Weylloop.jl`, which
implements LiE-style systematic orbit traversal.  Rather than a hash-set BFS
that scales with orbit size, it converts weight coordinates to the **ε-basis**
where classical Weyl subgroups act as permutations (type A) or
permutations + sign flips (types B/C/D).  Orbits are enumerated via
lexicographic permutation generation and Gray-code sign flips, eliminating
the ``O(|\text{orbit}|)`` hash-set overhead that would otherwise dominate for
large orbits (e.g., E₈ orbits with millions of elements).  For exceptional
types, precomputed coset representatives reduce the problem to the classical
case.

## API reference

```@docs
clear_caches!
configure_caches!
cache_info
```
## Internals reference

These are internal functions not part of the public API.  They are
documented here for contributors and advanced users.

### Weyl group internals

```@docs
Semisimple._explain_rmul
Semisimple.weylloop
```

### Cache internals

```@docs
Semisimple._apply_cache_preferences!
```

### Character internals

```@docs
Semisimple.dot_reduce
Semisimple.brauer_klimyk
Semisimple._brauer_klimyk_dominant
Semisimple._expand_dominant_orbits
Semisimple._vdecomp
Semisimple._tensor_characters
```

### Littlewood–Richardson internals (type A)

```@docs
Semisimple._weight_to_partition
Semisimple._lr_coefficients
Semisimple._n_tableaux
```

### Plethysm internals (Murnaghan–Nakayama)

```@docs
Semisimple._partitions
Semisimple._classord
Semisimple._mn_char_val
Semisimple._mn_recurse!
```
