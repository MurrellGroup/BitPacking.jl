"""
    NarrowArray{T}(array::AbstractArray)
    NarrowArray{T,N,L}(array::AbstractArray)
    NarrowArray{T}(undef, dims...)

Array wrapper whose parent stores packed [`NArray`](@ref) chunks.

`NarrowArray{T}` presents an `AbstractArray{T}` interface while storing groups
of logical values in the first dimension as `NVector` chunks. For an element type
`T`, the default chunk length is `pack_count(T) == 8 ÷ gcd(bitwidth(T), 8)`.
Use `NarrowArray{T,N,L}` or `NarrowVector{T,L}` to choose a wider chunk length.

The constructor packs an existing logical array:

```julia
julia> x = NarrowArray{Bool}([true, false, true, false, true, false, true, false])
8-element NarrowVector{Bool, 8, Vector{NVector{Bool, 8, UInt8}}}:
 1
 0
 1
 0
 1
 0
 1
 0
```

`NarrowArray{T}(undef, dims...)` allocates an uninitialized one on the CPU, and
`similar(array, Narrow(T), dims)` one on the backend of `array`.

The input's first dimension must contain whole chunks. For example,
`NarrowArray{Bool}` requires the first dimension to be divisible by 8, and a
4-bit element type requires it to be divisible by 2.

`NarrowArray{T}(x)` converts values to `T` before packing when `eltype(x) != T`.
`parent(x)` exposes the packed chunk array. `copy(x)` materializes the logical
values, while `reinterpret(T, x)` reinterprets the whole logical bit buffer and
rescales the leading dimension by `bitwidth`. Display uses a host-adapted copy
so GPU-backed parents do not print through scalar indexing.

Broadcasts read and write whole chunks: `f.(x, y)` unpacks each chunk of `x`
once, evaluates `f` on its values, and stores the results on the backend of the
parent, and `dest .= f.(x, y)` into a `NarrowArray` packs each chunk of results
in place, without a dense temporary. On a GPU each is a single kernel. As
`BitArray` does for `Bool`, a result whose element type is narrow (its
[`bitwidth`](@ref) is less than its slot in an array) is a `NarrowArray`, when
the chunk lengths of the `NarrowArray` arguments, which divide dimension 1, show
that it holds whole chunks of the result: `.!x` of a `NarrowArray{Bool}` is a
`NarrowArray{Bool}`. Other results are dense, so that the type of a result
depends on types alone. `vec`, `reshape`, `view(x, :, ...)` and `x[:, ...]` keep
whole chunks along dimension 1, so they stay packed, and `copyto!` and `fill!`
work on the chunks.

Reductions of the whole array (`mapreduce`, `sum`, `maximum`, `any`, `all`,
`count`, `==`, `isequal`) also read whole chunks, and reduce over the chunks on
the backend of the parent. `count` and `==` of `Bool` values count and compare
their bits, as for a `BitArray`. Like reductions of GPU arrays, `any`, `all` and
`==` read every value rather than stopping at the first that decides them.
Reductions along `dims` that include dimension 1 fold the values of each
chunk and reduce the chunks along `dims` on the backend; other reductions along
`dims` unpack into a dense array on the backend first.

`map(f, x, ys...)` over arrays of the same dimensionality is `f.(x, ys...)`,
and so packed for narrow results, as `map` of a `BitArray` is. Unlike Base's
`map`, which truncates vectors of different lengths to the shortest, it throws
a `DimensionMismatch` for arguments of different axes, since a truncated result
could split chunks. `map!` into a `NarrowArray` broadcasts when all axes match.
"""
struct NarrowArray{T,N,L,A<:AbstractArray{<:NVector{T,L},N}} <: AbstractArray{T,N}
    parent::A
end

pack_count(::Type{T}) where T = 8 ÷ gcd(bitwidth(T), 8)

function check_chunk_length(::Type{T}, L) where T
    L isa Integer ||
        throw(ArgumentError("NarrowArray{$T} chunk length must be an integer, got $L"))
    L >= 1 ||
        throw(ArgumentError("NarrowArray{$T} chunk length must be positive, got $L"))

    bits = bitwidth(T) * Int(L)
    bits % 8 == 0 ||
        throw(ArgumentError("NarrowArray{$T,$L} chunks must contain a whole number of bytes, got $bits bits"))
    return Int(L)
end

NarrowArray{T}(arr::AbstractArray{S,N}) where {T,S,N} =
    NarrowArray{T,N,pack_count(T)}(arr)

NarrowArray{T,N}(arr::AbstractArray{S,N}) where {T,N,S} =
    NarrowArray{T,N,pack_count(T)}(arr)

function NarrowArray{T,N,L}(arr::AbstractArray{S,N}) where {T,N,L,S}
    isbitstype(S) ||
        throw(ArgumentError("NarrowArray{$T} input element type must be a bitstype, got $S"))

    chunk_length = check_chunk_length(T, L)
    size(arr, 1) % chunk_length == 0 ||
        throw(ArgumentError("the first dimension of a NarrowArray{$T,$N,$L} input must be divisible by $chunk_length, got $(size(arr, 1))"))

    # the NVector constructor converts each value to `T`
    chunks = GC.@preserve arr NVector{T,chunk_length}.(dense_chunks(Val(chunk_length), arr))
    return NarrowArray(chunks)
end

# Dense values and chunks convert through a view of the dense array's first
# dimension as runs of `L` values, each an `NTuple`. For an `Array` the view is
# an `Array` over the same memory, which indexes many times faster than Base's
# `ReinterpretArray`, so the caller must `GC.@preserve` the dense array while
# using it. Other arrays, such as GPU arrays, use `reinterpret`. That refuses a
# primitive type with unused bits (Julia 1.14+) or with an array stride above
# its `sizeof` (a 24-bit primitive type before 1.14), so for those the
# conversions go through raw bits, at the cost of a temporary. They map
# closures over `T` because `from_raw_bits.(T, x)` does not infer when `T` is a
# static parameter, and GPU broadcasts need it to.

# Whether `NTuple{L,T}` lays out its values at the array stride of `T`
@generated function runs_match_array(::Type{T}, ::Val{L}) where {T,L}
    R = NTuple{L,T}
    stride = Base.aligned_sizeof(T)
    return isbitstype(T) && Base.aligned_sizeof(R) == L * stride &&
        all(k -> fieldoffset(R, k) == (k - 1) * stride, 1:L)
end

# The `Array` of runs over the memory of `dense`, which must be preserved
function array_runs(::Val{L}, dense::Array{T}) where {L,T}
    dims = (size(dense, 1) ÷ L, Base.tail(size(dense))...)
    return unsafe_wrap(Array, Ptr{NTuple{L,T}}(pointer(dense)), dims)
end

# The first dimension of `dense` as runs of `L` values, each an `NTuple`.
function dense_chunks(::Val{L}, dense::AbstractArray{T}) where {L,T}
    dense isa Array && runs_match_array(T, Val(L)) && return array_runs(Val(L), dense)
    array_reinterpret_fails(T) || return reinterpret(NTuple{L,T}, dense)
    raw = reinterpret(NTuple{L,raw_type(T)}, raw_bits.(dense))
    return Broadcast.broadcasted(chunk -> map(bits -> from_raw_bits(T, bits), chunk), raw)
end

# The inverse of `dense_chunks`: the values of `arr` as `T`, in a new dense
# array on the backend of its parent. The unpacked chunks are written straight
# into the result, viewed as runs of `L` values, so there is no temporary.
function dense_values(::Type{T}, arr::NarrowArray{<:Any,N,L}) where {T,N,L}
    chunks = parent(arr)
    dense = similar(chunks, T, size(arr))
    if dense isa Array && runs_match_array(T, Val(L))
        # A loop, not a broadcast: cuTile's compiler reaches this method through
        # any `copy(x)` whose `x` it infers as `Any`, and on Julia 1.11 and 1.12
        # it never finishes inferring a broadcast into these runs
        # (JuliaGPU/cuTile.jl#358). The loop is also faster for matrices.
        GC.@preserve dense begin
            runs = array_runs(Val(L), dense)
            @inbounds for i in eachindex(runs, chunks)
                runs[i] = Tuple(SVector{L,T}(chunks[i]))
            end
        end
    elseif array_reinterpret_fails(T)
        raw = similar(chunks, raw_type(T), size(arr))
        reinterpret(NTuple{L,raw_type(T)}, raw) .= (chunk -> raw_chunk(T, chunk)).(chunks)
        dense .= (bits -> from_raw_bits(T, bits)).(raw)
    else
        reinterpret(NTuple{L,T}, dense) .= Tuple.(SVector{L,T}.(chunks))
    end
    return dense
end

raw_chunk(::Type{T}, xs) where T = map(x -> raw_bits(convert(T, x)), Tuple(xs))

# Uninitialized arrays have no padding to clear: chunks are whole bytes of values.
NarrowArray{T}(::UndefInitializer, dims::Dims{N}) where {T,N} =
    NarrowArray{T,N,pack_count(T)}(undef, dims)
NarrowArray{T,N}(::UndefInitializer, dims::Dims{N}) where {T,N} =
    NarrowArray{T,N,pack_count(T)}(undef, dims)
function NarrowArray{T,N,L}(::UndefInitializer, dims::Dims{N}) where {T,N,L}
    N >= 1 ||
        throw(ArgumentError("a NarrowArray{$T} needs at least one dimension to chunk along"))
    chunk_length = check_chunk_length(T, L)
    first(dims) % chunk_length == 0 ||
        throw(ArgumentError("the first dimension of a NarrowArray{$T,$N,$L} must be divisible by $chunk_length, got $(first(dims))"))
    chunk_dims = (first(dims) ÷ chunk_length, Base.tail(dims)...)
    return NarrowArray(Array{narrow_chunk_type(T, chunk_length),N}(undef, chunk_dims))
end
NarrowArray{T}(::UndefInitializer, dims::Integer...) where T =
    NarrowArray{T}(undef, map(Int, dims))
NarrowArray{T,N}(::UndefInitializer, dims::Vararg{Integer,N}) where {T,N} =
    NarrowArray{T,N}(undef, map(Int, dims))
NarrowArray{T,N,L}(::UndefInitializer, dims::Vararg{Integer,N}) where {T,N,L} =
    NarrowArray{T,N,L}(undef, map(Int, dims))

NarrowArray{T}(arr::NarrowArray{T}) where T = arr
NarrowArray{T,N}(arr::NarrowArray{T,N}) where {T,N} = arr
NarrowArray{T,N,L}(arr::NarrowArray{T,N,L}) where {T,N,L} = arr
NarrowArray{T}(arr::NarrowArray{<:Any,N}) where {T,N} = NarrowArray{T,N,pack_count(T)}(arr)
# Repacks chunk by chunk, on the backend of the parent, converting each value
function NarrowArray{T,N,L}(arr::NarrowArray{S,N}) where {T,N,L,S}
    chunk_length = check_chunk_length(T, L)
    size(arr, 1) % chunk_length == 0 ||
        throw(ArgumentError("the first dimension of a NarrowArray{$T,$N,$L} input must be divisible by $chunk_length, got $(size(arr, 1))"))
    chunk_dims = (size(arr, 1) ÷ chunk_length, Base.tail(size(arr))...)
    dest = NarrowArray(similar(parent(arr), narrow_chunk_type(T, chunk_length), chunk_dims))
    return dest .= arr
end

const NarrowVector{T,L,A<:AbstractVector{<:NVector{T,L}}} = NarrowArray{T,1,L,A}
const NarrowMatrix{T,L,A<:AbstractMatrix{<:NVector{T,L}}} = NarrowArray{T,2,L,A}

Base.parent(arr::NarrowArray) = arr.parent

Adapt.adapt_structure(to, arr::NarrowArray) = NarrowArray(Adapt.adapt(to, parent(arr)))

inner_size(arr::NarrowArray, i::Integer) = size(eltype(parent(arr)), i)
inner_size(arr::NarrowArray{<:Any,N}) where N = ntuple(i -> inner_size(arr, i), Val(N))

# `size(arr, d)` is Base's, `size(arr)[d]`: a method of its own would be more
# specific than Base's for every array, and loading BitPacking would invalidate
# code compiled for `size(x, d)` on arrays of types not known at compile time
Base.size(arr::NarrowArray) = size(parent(arr)) .* inner_size(arr)

# Chunks run along dimension 1, which holds a whole number of them, so the
# elements in linear order are the chunks in linear order, each read lane by
# lane: element `i` is lane `(i - 1) % L + 1` of chunk `(i - 1) ÷ L + 1`. A
# NarrowArray therefore indexes linearly exactly when its parent does.
Base.IndexStyle(::Type{<:NarrowArray{<:Any,<:Any,<:Any,A}}) where A = IndexStyle(A)

# The index of the chunk holding element `i`, and the element's index within it.
# Only dimension 1 has an inner index. The index is in bounds, so unsigned
# division is exact, and by a power-of-two chunk length it is a shift and a mask.
@inline function chunk_index(::NarrowArray{<:Any,N,L}, i::NTuple{N,Int}) where {N,L}
    outer, inner = divrem((first(i) - 1) % UInt, UInt(L))
    return ((outer % Int) + 1, Base.tail(i)...), (inner % Int) + 1
end
@inline function chunk_index(::NarrowArray{<:Any,<:Any,L}, i::Int) where L
    outer, inner = divrem((i - 1) % UInt, UInt(L))
    return (outer % Int) + 1, (inner % Int) + 1
end

Base.@propagate_inbounds function Base.getindex(arr::NarrowArray, i::Int)
    @boundscheck checkbounds(arr, i)
    outer, inner = chunk_index(arr, i)
    return @inbounds parent(arr)[outer][inner]
end

Base.@propagate_inbounds function Base.getindex(arr::NarrowArray{T,N}, i::Vararg{Int,N}) where {T,N}
    @boundscheck checkbounds(arr, i...)
    outer, inner = chunk_index(arr, i)
    return @inbounds parent(arr)[outer...][inner]
end

# Writes one element by repacking its chunk. On a GPU parent this is scalar
# indexing, as for any GPU array.
Base.@propagate_inbounds function Base.setindex!(arr::NarrowArray{T}, x, i::Int) where T
    @boundscheck checkbounds(arr, i)
    outer, inner = chunk_index(arr, i)
    chunks = parent(arr)
    @inbounds chunks[outer] = Base.setindex(chunks[outer], convert(T, x), inner)
    return arr
end

Base.@propagate_inbounds function Base.setindex!(arr::NarrowArray{T,N}, x, i::Vararg{Int,N}) where {T,N}
    @boundscheck checkbounds(arr, i...)
    outer, inner = chunk_index(arr, i)
    chunks = parent(arr)
    @inbounds chunks[outer...] = Base.setindex(chunks[outer...], convert(T, x), inner)
    return arr
end

# For a vector the linear and the Cartesian index are the same
Base.@propagate_inbounds Base.getindex(arr::NarrowVector, i::Int) =
    @invoke Base.getindex(arr::NarrowArray, i::Int)
Base.@propagate_inbounds Base.setindex!(arr::NarrowVector, x, i::Int) =
    @invoke Base.setindex!(arr::NarrowArray, x, i::Int)

function narrow_chunk_type(::Type{T}, L=pack_count(T)) where T
    chunk_length = check_chunk_length(T, L)
    return NArray{T,1,Tuple{chunk_length},storage_type(bitwidth(T) * chunk_length)}
end

# The same bits along dimension 1 as `T`: a plain array when `T` fills its
# bytes, and a `NarrowArray{T}` otherwise. Chunks are whole bytes, so the bits
# along dimension 1 are a multiple of 8, and when they are also a multiple of
# `bitwidth(T)` they are whole `T` chunks.
function Base.reinterpret(::Type{T′}, arr::NarrowArray{S}) where {T′,S}
    T = concrete_element(T′)
    source_bits = bitwidth(S)
    target_bits = check_bitwidth(T)
    T === S && target_bits != 8 * sizeof(T) && return arr
    (size(arr, 1) * source_bits) % target_bits == 0 ||
        throw(ArgumentError("cannot reinterpret $(size(arr, 1)) $source_bits-bit value(s) as $target_bits-bit $T"))

    bytes = reinterpret(UInt8, parent(arr))
    if target_bits == 8 * sizeof(T)
        return reinterpret(T, bytes)
    else
        return NarrowArray(reinterpret(narrow_chunk_type(T), bytes))
    end
end

Base.copy(arr::NarrowArray{T}) where T = dense_values(T, arr)
# Through the host, rather than value by value, for a GPU parent
Base.Array{T,N}(arr::NarrowArray{<:Any,N}) where {T,N} = dense_values(T, Adapt.adapt(Array, arr))

# Operations that act on whole chunks act on the parent. Element order is chunk
# order, so anything that keeps whole chunks along dimension 1 is the same
# operation on the parent, and the result stays packed.

Base.dataids(arr::NarrowArray) = Base.dataids(parent(arr))
Base.unaliascopy(arr::NarrowArray) = NarrowArray(Base.unaliascopy(parent(arr)))

# Like `similar`, `reshape` refuses a first dimension that would split chunks,
# so that its result is always a NarrowArray. `vec` always keeps whole chunks.
function Base.reshape(arr::NarrowArray{T,<:Any,L}, dims::Dims) where {T,L}
    isempty(dims) &&
        throw(ArgumentError("a NarrowArray{$T} needs at least one dimension to chunk along"))
    prod(dims) == length(arr) ||
        throw(DimensionMismatch("new dimensions $dims must be consistent with array length $(length(arr))"))
    first(dims) % L == 0 ||
        throw(ArgumentError("the first dimension of a NarrowArray{$T} with chunk length $L must be divisible by $L, got $(first(dims)); reshape(copy(arr), dims) reshapes the unpacked values"))
    return NarrowArray(reshape(parent(arr), (first(dims) ÷ L, Base.tail(dims)...)))
end

# With all of dimension 1, an index into the elements selects the same chunks
# as into the parent: the other dimensions match, and a single `:` reads both
# in linear order.
Base.view(arr::NarrowArray, ::Colon, I...) = NarrowArray(view(parent(arr), :, I...))
Base.@propagate_inbounds Base.getindex(arr::NarrowArray, ::Colon, I...) =
    NarrowArray(parent(arr)[:, I...])

function Base.copyto!(dest::NarrowArray{T,<:Any,L}, src::NarrowArray{T,<:Any,L}) where {T,L}
    copyto!(parent(dest), parent(src))
    return dest
end

function Base.fill!(arr::NarrowArray{T,<:Any,L}, x) where {T,L}
    value = convert(T, x)
    fill!(parent(arr), eltype(parent(arr))(ntuple(_ -> value, Val(L))))
    return arr
end

"""
    Narrow(T)

Representation tag for the packed form of logical element type `T`. A `Narrow`
instance substitutes for a `Type` in array operations whose result is a
[`NarrowArray{T}`](@ref):

| operation     | to a `NarrowArray{T}`             | from a `NarrowArray`         |
|:--------------|:----------------------------------|:-----------------------------|
| `reinterpret` | `reinterpret(Narrow(T), data)`    | `reinterpret(T, narr)`       |
| broadcast     | `Narrow(T).(array)`               | `T.(narr)`                   |
| `similar`     | `similar(array, Narrow(T), dims)` | `similar(narr, T, dims)`     |

For broadcast these are value conversions: `Narrow(T).(array)` packs values into
a `NarrowArray{T}`, and `T.(narr)` converts them to dense `T` values when `T`
fills its slot in an array (`Float32`), and to a `NarrowArray{T}` when it is
narrow (see [`NarrowArray`](@ref)); `copy(narr)` always unpacks to a dense array.
`reinterpret`
never converts and never unpacks: `reinterpret(Narrow(T), data)` views the bytes
or packed chunks of `data` as a `NarrowArray{T}`, and `reinterpret(T, narr)`
views the packed bits of `narr` as `T`, which is a plain array when `T` fills
its bytes (`UInt8`, `Float32`) and a `NarrowArray{T}` otherwise (`Bool`, a 4-bit
float). Both keep the bits and rescale dimension 1. `similar(array, Narrow(T),
dims)` allocates an uninitialized `NarrowArray{T}` of logical size `dims` whose
chunk parent follows the backend of `array`, and `similar(narr, T, dims)` a dense
array on the backend of `narr`.

`Narrow(T).(array)` makes the narrowing explicit where `NarrowArray{T}(array)`
hides it; the equivalent in-place form is `dest .= expr` for a preallocated
`NarrowArray{T}` destination. All forms use the default chunk length
`pack_count(T)`, so the leading dimension must be a whole number of chunks.

`Narrow(T).(x)` asks the broadcast style of `x`, as any broadcast does, and packs
for array styles, on the CPU and on GPUs. An array type with a broadcast style
of its own, such as a lazy or traced array, takes it over with one method,
`Base.Broadcast.broadcasted(::ItsStyle, ::Narrow, x)`, which serves
`Narrow(T).(x)` and a fused `Narrow(T).(f.(x))` alike. Without that method, a
style that is not an array style receives the lazy `Broadcasted` of `Narrow(T)`
in its `copy`. Base's own `DefaultArrayStyle` always packs.
"""
struct Narrow{T} end

Narrow(::Type{T}) where T = Narrow{T}()

# The dense forms delegate to the parent so the result follows its backend.
Base.similar(arr::NarrowArray, T::Type, dims::Dims) = similar(parent(arr), T, dims)

# The eltype-less forms stay narrow and preserve the array's own chunk length.
Base.similar(arr::NarrowArray) = NarrowArray(similar(parent(arr)))
function Base.similar(arr::NarrowArray{T,<:Any,L}, dims::Dims) where {T,L}
    first(dims) % L == 0 ||
        throw(ArgumentError("the first dimension of a NarrowArray{$T} with chunk length $L must be divisible by $L, got $(first(dims))"))
    return NarrowArray(similar(parent(arr), (first(dims) ÷ L, Base.tail(dims)...)))
end

# `dims` is the logical size: `size(similar(arr, Narrow(T), dims)) == dims`.
function Base.similar(arr::AbstractArray, ::Narrow{T}, dims::Dims) where T
    isempty(dims) &&
        throw(ArgumentError("a NarrowArray{$T} needs at least one dimension to chunk along"))
    L = pack_count(T)
    first(dims) % L == 0 ||
        throw(ArgumentError("the first dimension of a NarrowArray{$T} must be divisible by $L, got $(first(dims))"))
    return NarrowArray(similar(arr, narrow_chunk_type(T), (first(dims) ÷ L, Base.tail(dims)...)))
end

Base.similar(arr::AbstractArray, n::Narrow) = similar(arr, n, size(arr))
Base.similar(arr::AbstractArray, n::Narrow, dims::Integer...) = similar(arr, n, map(Int, dims))

Base.reinterpret(::Narrow{T}, arr::AbstractArray) where T =
    NarrowArray(reinterpret(narrow_chunk_type(T), arr))

function Base.print_array(io::IO, arr::NarrowArray)
    host = Adapt.adapt(Array, arr)
    if host isa AbstractVecOrMat
        return @invoke Base.print_array(io::IO, host::AbstractVecOrMat)
    else
        return @invoke Base.print_array(io::IO, host::AbstractArray)
    end
end

# The one-line form, as in `string(x)` and test failures, reads values one at a
# time too
Base.show(io::IO, arr::NarrowArray) = @invoke Base.show(io::IO, Adapt.adapt(Array, arr)::AbstractArray)
