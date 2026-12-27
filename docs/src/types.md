# Dynkin types and Cartan matrices

## Dynkin types

Over ``\mathbb{C}``, every finite-dimensional semisimple Lie algebra is
classified up to isomorphism by its **Dynkin type**, a combinatorial datum that
encodes the root system.
In Semisimple.jl a Dynkin type is an ordinary value, such as `TypeA(3)` or `TypeB(4)`,
which carries its Cartan data. Types are interned, so constructing the same type
twice returns the same object.

### Simple types

The classical families `TypeA(N)`, `TypeB(N)`, `TypeC(N)`, `TypeD(N)`,
and the exceptional types `TypeE(6)`, `TypeE(7)`, `TypeE(8)`, `TypeF4`, `TypeG2`:

```jldoctest types
julia> using Semisimple

julia> rank(TypeA(3))
3

julia> rank(TypeG2)
2

julia> n_positive_roots(TypeA(3))
6

julia> n_positive_roots(TypeE(8))
120
```

```@docs
DynkinType
TypeA
TypeB
TypeC
TypeD
TypeE
TypeF4
TypeG2
rank
n_positive_roots
```

### Dynkin diagrams

The function `dynkin_diagram` produces a text rendering of the Dynkin diagram
following Bourbaki labelling conventions. This includes the correct arrow
directions for non-simply-laced types and the branching for types D and E.

The return value is a [`DynkinDiagram`](@ref) object that pretty-prints
automatically in the REPL without requiring `println`:

```jldoctest types
julia> dynkin_diagram(TypeA(4))
○───○───○───○
1   2   3   4

julia> dynkin_diagram(TypeG2)
○≡<≡○
1   2
```

For types with branching (D and E), the diagram shows the fork:

```@example
using Semisimple  # hide
dynkin_diagram(TypeD(5))
```

```@example
using Semisimple  # hide
dynkin_diagram(TypeE(6))
```

```@docs
DynkinDiagram
dynkin_diagram
```

### Product types

Direct products of simple types are represented by `ProductDynkinType`.
The Dynkin diagram shows each component separately:

```jldoctest types
julia> PT = ProductDynkinType(TypeA(2), TypeB(2));

julia> rank(PT)
4

julia> n_components(PT)
2

julia> component_ranks(PT)
(2, 2)

julia> component_offsets(PT)
(0, 2)
```

```@example
using Semisimple  # hide
PT = ProductDynkinType(TypeA(2), TypeB(2))
dynkin_diagram(PT)
```

```@docs
ProductDynkinType
n_components
component_type
component_ranks
component_offsets
```

### Validation

Invalid ranks are caught at construction time:

```jldoctest types
julia> TypeA(0)
ERROR: ArgumentError: TypeA(N) requires N ≥ 1, got N=0
[...]

julia> TypeD(2)
ERROR: ArgumentError: TypeD(N) requires N ≥ 3, got N=2
[...]
```

## Cartan matrices

The Cartan matrix ``C_{ij} = \langle \alpha_i^\vee, \alpha_j \rangle``
is computed when the Dynkin type is constructed. The conventions follow
Bourbaki. With this convention, column ``i`` of ``C`` gives the simple root
``\alpha_i`` in the fundamental weight basis: ``\alpha_i = \sum_j C_{ji}\omega_j``.

```jldoctest types
julia> cartan_matrix(TypeA(3))
3×3 Matrix{Int64}:
  2  -1   0
 -1   2  -1
  0  -1   2

julia> cartan_matrix(TypeG2)
2×2 Matrix{Int64}:
  2  -3
 -1   2

julia> cartan_matrix(TypeB(2))
2×2 Matrix{Int64}:
  2  -1
 -2   2
```

### Symmetriser

The vector ``d`` such that ``\operatorname{diag}(d) \cdot C`` is symmetric.
For simply-laced types (A, D, E) all entries are 1:

```jldoctest types
julia> cartan_symmetrizer(TypeA(3))
3-element Vector{Int64}:
 1
 1
 1

julia> cartan_symmetrizer(TypeG2)
2-element Vector{Int64}:
 1
 3

julia> cartan_symmetrizer(TypeB(2))
2-element Vector{Int64}:
 2
 1
```

### Bilinear form and inverse

The symmetric bilinear form ``B = \operatorname{diag}(d) \cdot C`` and
the rational inverse ``C^{-1}``:

```jldoctest types
julia> cartan_bilinear_form(TypeA(3))
3×3 Matrix{Int64}:
  2  -1   0
 -1   2  -1
  0  -1   2

julia> cartan_matrix_inverse(TypeA(3))
3×3 Matrix{Rational{Int64}}:
 3//4  1//2  1//4
 1//2   1    1//2
 1//4  1//2  3//4
```

```@docs
cartan_matrix
cartan_symmetrizer
cartan_bilinear_form
cartan_matrix_inverse
cartan_determinant
```

## Dimension

The dimension of the semisimple Lie algebra equals
``r + 2n`` where ``r`` is the rank and ``n`` is the number of positive roots:

```jldoctest types
julia> dimension(TypeA(3))   # dim sl_4(C) = 15
15

julia> dimension(TypeE(8))   # dim(E_8) = 248
248

julia> dimension(ProductDynkinType(TypeA(1), TypeA(1)))   # dim(sl_2(C) + sl_2(C)) = 6
6
```

```@docs
dimension
```

### Scaled bilinear form

The scaled bilinear form on the fundamental weight basis, used internally
by Freudenthal's formula:

```@docs
omega_bilinear_form_scaled
```

### Connection index

The determinant of the Cartan matrix is the **connection index**, which gives the index
of the root lattice $Q$ in the weight lattice $P$:

$$\det(C) = [P : Q]$$

For simply-laced types (A, D, E), the index varies by type. For multiply-laced types,
the determinant encodes how the roots and weights are related:

```jldoctest types
julia> using Semisimple

julia> cartan_determinant(TypeA(3))   # A3: det = 4 = n+1
4

julia> cartan_determinant(TypeB(2))   # B2 multiply-laced
2

julia> cartan_determinant(TypeG2)
1
```

## Parsing and sub-diagrams

Read a Dynkin type from a string, and read off the type induced on a subset of the vertices.
The latter identifies the semisimple part of the Levi factor of a parabolic subgroup.

```@docs
parse_dynkin_type
sub_dynkin_type
sub_dynkin_ordering
sub_dynkin_type_with_ordering
```
