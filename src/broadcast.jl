using Base.Broadcast: Broadcasted, BroadcastStyle

# Broadcasting over NarrowArrays runs over whole chunks rather than over
# elements. A fused broadcast such as `dest .= f.(narr, dense, scalar)` becomes
# one broadcast over the chunk array of the result, on the backend of the
# parents: each step reads `L` values from every argument at once, unpacking a
# chunk of a NarrowArray in one go, evaluates `f` on each of the `L` lanes, and
# packs or stores the `L` results. There is no dense temporary, LLVM vectorizes
# the loop across chunks, and on a GPU it is a single kernel.
#
# This takes a chunk length `L` that divides the length of dimension 1, which is
# that of the destination when it is a NarrowArray, and otherwise that of the
# first NarrowArray argument. Each array argument becomes `Runs{L}`, its values
# along dimension 1 in runs of `L`, unless it has length 1 along dimension 1, in
# which case its value is the same for every lane and it is passed as it is.
# Anything else falls back to indexing elements on the parent's backend.

# The broadcast style of a NarrowArray whose parent broadcasts with style `S`.
# It takes precedence over the styles of other arguments, which are combined
# into `S`, so that the result is computed on the backend of the parents.
struct NarrowStyle{S<:BroadcastStyle} <: BroadcastStyle end

NarrowStyle(::S) where S<:BroadcastStyle = NarrowStyle{S}()
backend_style(::NarrowStyle{S}) where S = S()
backend_style(style::BroadcastStyle) = style

Broadcast.BroadcastStyle(::Type{<:NarrowArray{<:Any,<:Any,<:Any,A}}) where A =
    NarrowStyle(BroadcastStyle(A))

Broadcast.BroadcastStyle(::S, ::S) where S<:NarrowStyle = S()
Broadcast.BroadcastStyle(a::NarrowStyle, ::Broadcast.Unknown) = a
Broadcast.BroadcastStyle(a::NarrowStyle, b::NarrowStyle) =
    NarrowStyle(Broadcast.result_style(backend_style(a), backend_style(b)))
Broadcast.BroadcastStyle(a::NarrowStyle, b::BroadcastStyle) =
    NarrowStyle(Broadcast.result_style(backend_style(a), b))

backend(bc::Broadcasted) = convert(Broadcasted{typeof(backend_style(bc.style))}, bc)

Base.similar(bc::Broadcasted{<:NarrowStyle}, ::Type{T}, dims) where T =
    similar(backend(bc), T, dims)

# The result, on the backend of the parents. A narrow element type, one whose
# value bits are fewer than those of its slot in an array, such as `Bool` or a
# 4-bit float, gives a NarrowArray, as `Bool` gives a `BitArray` in Base. That
# needs dimension 1 to hold whole chunks of the result, which the arguments
# guarantee only when the lcm of their chunk lengths is a multiple of the
# result's: `Bool` arguments (8) give a packed `Bool` result, but 4-bit arguments
# (2) give a dense one, whatever their length, so that the type of the result
# depends on types alone. Any other result is dense, as a plain `Array` rather
# than a `BitArray` on the CPU, since a `BitArray` is written one bit at a time.
@inline function Base.copy(bc::Broadcasted{<:NarrowStyle})
    ElType = Broadcast.combine_eltypes(bc.f, bc.args)
    Base.isconcretetype(ElType) || return copy(backend(bc))
    # `Val`, so that the choice is made by dispatch rather than by constant
    # propagation, which Julia 1.11 does not carry into `result_array`
    packed = Val(packs_result(ElType, whole_chunk_length(bc)))
    return copyto!(result_array(bc, ElType, packed), bc)
end

# A length that dimension 1 of the result is a multiple of, from the types of
# the arguments: a NarrowArray argument with chunks of more than one value spans
# dimension 1, so every chunk length divides it, and so does their lcm. Taking
# all of them, not only the first, keeps the result type independent of the
# order of the arguments.
whole_chunk_length(args::Tuple{}) = nothing
@inline whole_chunk_length(args::Tuple) =
    lcm_chunk_length(whole_chunk_length(first(args)), whole_chunk_length(Base.tail(args)))
whole_chunk_length(bc::Broadcasted) = whole_chunk_length(bc.args)
whole_chunk_length(::NarrowArray{<:Any,<:Any,L}) where L = L
whole_chunk_length(x) = nothing

lcm_chunk_length(a, ::Nothing) = a
lcm_chunk_length(::Nothing, b) = b
lcm_chunk_length(::Nothing, ::Nothing) = nothing
lcm_chunk_length(a::Int, b::Int) = lcm(a, b)

is_narrow(::Type{R}) where R =
    isbitstype(R) && bitwidth(R) < 8 * Base.aligned_sizeof(R) && bitwidth(R) <= MAX_BITWIDTH

packs_result(::Type{R}, L) where R = L !== nothing && is_narrow(R) && L % pack_count(R) == 0

function result_array(bc::Broadcasted, ::Type{R}, ::Val{true}) where R
    dims = axes(bc)
    chunk_dims = (Base.OneTo(length(first(dims)) ÷ pack_count(R)), Base.tail(dims)...)
    return NarrowArray(similar(backend(bc), narrow_chunk_type(R), chunk_dims))
end
function result_array(bc::Broadcasted, ::Type{R}, ::Val{false}) where R
    backend_style(bc.style) isa Broadcast.DefaultArrayStyle && return similar(Array{R}, axes(bc))
    return similar(backend(bc), R, axes(bc))
end

@inline function Base.copyto!(dest::AbstractArray, bc::Broadcasted{<:NarrowStyle})
    axes(dest) == axes(bc) || Broadcast.throwdm(axes(dest), axes(bc))
    return chunked_copyto!(dest, bc)
end

# `dest .= x` into a NarrowArray, whatever the style of `x`
@inline function Broadcast.materialize!(dest::NarrowArray, bc::Broadcasted)
    style = Broadcast.combine_styles(dest, bc)
    return chunked_copyto!(dest, Broadcast.instantiate(Broadcasted(style, bc.f, bc.args, axes(dest))))
end

# `Narrow(T).(x)` packs the (fused) broadcast `x` into a new NarrowArray{T} on
# the backend of `x`. It asks the broadcast style of `x` through Base's hook,
# `broadcasted(style, Narrow(T), x)`, where it packs for array styles, which
# make the chunks with `similar`. Another style takes `Narrow(T)` over with a
# method `broadcasted(::ItsStyle, ::Narrow, x)`, which serves `x` and a fused
# broadcast alike; a style that is not an array style and has no such method
# gets the lazy `Broadcasted` of `Narrow(T)` in its `copy`, as Base gives it a
# broadcast of any function. Base's own style packs without asking: it is no
# other package's to take over, and FillArrays' methods of the hook for any
# function and `DefaultArrayStyle` would make asking ambiguous.
@inline function Broadcast.broadcasted(n::Narrow, x)
    x′ = Broadcast.broadcastable(x)
    return broadcasted_narrow(Broadcast.combine_styles(x′), n, x′)
end

broadcasted_narrow(style::Broadcast.DefaultArrayStyle, n::Narrow, x) = pack_broadcast(style, n, x)
broadcasted_narrow(style::BroadcastStyle, n::Narrow, x) = Broadcast.broadcasted(style, n, x)

const PackingStyle = Union{Broadcast.AbstractArrayStyle,NarrowStyle{<:Broadcast.AbstractArrayStyle}}

Broadcast.broadcasted(style::PackingStyle, n::Narrow, x) = pack_broadcast(style, n, x)

function pack_broadcast(style::BroadcastStyle, ::Narrow{T}, x) where T
    bc = Broadcast.instantiate(x isa Broadcasted ? x : Broadcasted(style, identity, (x,)))
    dims = axes(bc)
    isempty(dims) &&
        throw(ArgumentError("a NarrowArray{$T} needs at least one dimension to chunk along"))
    L = pack_count(T)
    length(first(dims)) % L == 0 ||
        throw(ArgumentError("the first dimension of a NarrowArray{$T} must be divisible by $L, got $(length(first(dims)))"))
    chunk_dims = (Base.OneTo(length(first(dims)) ÷ L), Base.tail(dims)...)
    dest = NarrowArray(similar(backend(bc), narrow_chunk_type(T), chunk_dims))
    return Broadcast.materialize!(dest, bc)
end

## lanes

# The values of `L` consecutive elements along dimension 1. A type of its own,
# so that values that are already tuples are never mistaken for lanes.
struct Lanes{L,V<:NTuple{L,Any}}
    values::V
end

@inline lane(x::Lanes, k::Int) = @inbounds x.values[k]
@inline lane(x, ::Int) = x

# A type called as a function, held as a type parameter: a field holding a
# type is not plain data, so it could not be passed to a GPU kernel
struct Constructor{T} end
@inline (::Constructor{T})(xs...) where T = T(xs...)
callable(f) = f
callable(::Type{T}) where T = Constructor{T}()

# `f` lane by lane
struct LaneMap{L,F}
    f::F
end

LaneMap{L}(f) where L = (g = callable(f); LaneMap{L,typeof(g)}(g))

@inline (m::LaneMap{L})(xs...) where L =
    Lanes(ntuple(k -> m.f(map(x -> lane(x, k), xs)...), Val(L)))

# The lanes of the result, packed into a chunk `C` or as a tuple of `R`
struct Pack{C,F}
    f::F
end

Pack{C}(f) where C = Pack{C,typeof(f)}(f)

@inline (p::Pack{C})(xs...) where C = C(p.f(xs...).values)

struct Store{R,F}
    f::F
end

Store{R}(f) where R = Store{R,typeof(f)}(f)

@inline (s::Store{R})(xs...) where R = map(x -> convert(R, x)::R, s.f(xs...).values)

for W in (:LaneMap, :Pack, :Store)
    @eval Adapt.adapt_structure(to, m::$W{P}) where P = $W{P}(Adapt.adapt(to, m.f))
end

# The values of `data` along dimension 1 in runs of `L`, each read as `Lanes`
# and written from them. Dimension 1 of `data` holds a whole number of runs, so
# the runs in linear order are the elements in linear order.
# The element type gives the type of the values, so that the type of what a
# function of the lanes returns can be inferred, as backends that allocate an
# accumulator from it do.
struct Runs{L,N,A<:AbstractArray,E} <: AbstractArray{Lanes{L,<:NTuple{L,E}},N}
    data::A
end

Runs{L}(data::AbstractArray{E,N}) where {L,E,N} = Runs{L,N,typeof(data),E}(data)

Base.size(r::Runs{L}) where L = (size(r.data, 1) ÷ L, Base.tail(size(r.data))...)
Base.IndexStyle(::Type{<:Runs{<:Any,<:Any,A}}) where A = IndexStyle(A)
# The array read, which backends that search wrappers for the array with the
# memory (as AcceleratedKernels' reductions do) follow
Base.parent(r::Runs) = r.data
Base.dataids(r::Runs) = Base.dataids(r.data)
Base.unaliascopy(r::Runs{L}) where L = Runs{L}(Base.unaliascopy(r.data))
Adapt.adapt_structure(to, r::Runs{L}) where L = Runs{L}(Adapt.adapt(to, r.data))

# A run is in bounds when its index is, which is checked once rather than in
# the closure, where `@inbounds` from the caller would not reach
Base.@propagate_inbounds function Base.getindex(r::Runs{L}, i::Int) where L
    @boundscheck checkbounds(r, i)
    return Lanes(ntuple(k -> @inbounds(r.data[(i - 1) * L + k]), Val(L)))
end
Base.@propagate_inbounds function Base.getindex(r::Runs{L,N}, i::Vararg{Int,N}) where {L,N}
    @boundscheck checkbounds(r, i...)
    return Lanes(ntuple(k -> @inbounds(r.data[(first(i) - 1) * L + k, Base.tail(i)...]), Val(L)))
end
Base.@propagate_inbounds Base.getindex(r::Runs{L,1}, i::Int) where L =
    @invoke Base.getindex(r::Runs{L}, i::Int)

# A NarrowArray with the same chunk length reads a whole chunk at once
const ChunkRuns{L,N,T} = Runs{L,N,<:NarrowArray{T,N,L}}
Base.@propagate_inbounds Base.getindex(r::ChunkRuns, i::Int) =
    Lanes(Tuple(parent(r.data)[i]))
Base.@propagate_inbounds Base.getindex(r::ChunkRuns{L,N}, i::Vararg{Int,N}) where {L,N} =
    Lanes(Tuple(parent(r.data)[i...]))
Base.@propagate_inbounds Base.getindex(r::ChunkRuns{L,1}, i::Int) where L =
    Lanes(Tuple(parent(r.data)[i]))

Base.@propagate_inbounds function Base.setindex!(r::Runs{L}, x::Lanes{L}, i::Int) where L
    @boundscheck checkbounds(r, i)
    for k in 1:L
        @inbounds r.data[(i - 1) * L + k] = x.values[k]
    end
    return r
end
Base.@propagate_inbounds function Base.setindex!(r::Runs{L,N}, x::Lanes{L}, i::Vararg{Int,N}) where {L,N}
    @boundscheck checkbounds(r, i...)
    for k in 1:L
        @inbounds r.data[(first(i) - 1) * L + k, Base.tail(i)...] = x.values[k]
    end
    return r
end
Base.@propagate_inbounds Base.setindex!(r::Runs{L,1}, x::Lanes{L}, i::Int) where L =
    @invoke Base.setindex!(r::Runs{L}, x::Lanes{L}, i::Int)

# Base copies a source that might alias the destination, but a source read at
# the same chunk positions as it is written, as in `x .= f.(x)`, needs no copy.
reads_in_place(dest, src::Runs{L}) where L =
    (src.data isa NarrowArray{<:Any,<:Any,L} && parent(src.data) === dest) ||
    (dest isa Runs{L} && dest.data === src.data)
Broadcast.broadcast_unalias(dest, src::Runs) =
    reads_in_place(dest, src) ? src : Base.unalias(dest, src)
Broadcast.broadcast_unalias(::Nothing, src::Runs) = src

## lowering

# The chunk length: of the destination, or of the first NarrowArray argument
first_chunk_length(args::Tuple{}) = nothing
function first_chunk_length(args::Tuple)
    L = first_chunk_length(first(args))
    return L === nothing ? first_chunk_length(Base.tail(args)) : L
end
first_chunk_length(bc::Broadcasted) = first_chunk_length(bc.args)
first_chunk_length(::NarrowArray{<:Any,<:Any,L}) where L = L
first_chunk_length(x) = nothing

chunk_length(dest::NarrowArray{<:Any,<:Any,L}, bc) where L = L
chunk_length(dest, bc) = first_chunk_length(bc)

# Whether the arguments can be read in runs: tuples broadcast along dimension
# 1 as values, not as runs, and runs index from 1.
lowerable(bc::Broadcasted) = lowerable_args(bc.args)
lowerable(::Tuple) = false
lowerable(x::AbstractArray) = !Base.has_offset_axes(x)
lowerable(x) = true

# Whether every array argument spans dimension 1, as is usual, so that all of
# them become runs and the lowered broadcast has a type known in advance
spans(bc::Broadcasted, n) = spans_args(bc.args, n)
spans(x::AbstractArray, n) = size(x, 1) == n
spans(x, n) = true

# The broadcast over chunks: `n` is the length of dimension 1, or `nothing`
# when every array argument spans it
lower(bc::Broadcasted, ::Val{L}, n) where L =
    Broadcasted(nothing, LaneMap{L}(bc.f), lower_args(bc.args, Val(L), n))
lower(x::AbstractArray, ::Val{L}, n) where L = n === nothing || size(x, 1) == n ? Runs{L}(x) : x
lower(x, ::Val, n) = x

# Recursion over the arguments rather than `all` or `map` with a closure, which
# Julia 1.10 does not specialize for nested broadcasts, and so allocates
lowerable_args(::Tuple{}) = true
lowerable_args(args::Tuple) = lowerable(first(args)) && lowerable_args(Base.tail(args))
spans_args(::Tuple{}, n) = true
spans_args(args::Tuple, n) = spans(first(args), n) && spans_args(Base.tail(args), n)
lower_args(::Tuple{}, ::Val, n) = ()
lower_args(args::Tuple, ::Val{L}, n) where L =
    (lower(first(args), Val(L), n), lower_args(Base.tail(args), Val(L), n)...)

# The destination of the chunk broadcast, and what its function returns
chunk_target(dest::NarrowArray, style, ::Val{L}) where L = parent(dest), Pack{eltype(parent(dest))}
function chunk_target(dest::AbstractArray{R}, style, ::Val{L}) where {R,L}
    style isa Broadcast.DefaultArrayStyle && return Runs{L}(dest), identity
    # Other backends, such as GPUs, write to an array of their own: the
    # destination viewed as tuples of `L` values
    (array_reinterpret_fails(R) || !runs_match_array(R, Val(L))) && return nothing
    return reinterpret(NTuple{L,R}, dest), Store{R}
end

function chunked_copyto!(dest::AbstractArray, bc::Broadcasted)
    L = chunk_length(dest, bc)
    L === nothing && return unchunked_copyto!(dest, bc)
    return chunked_copyto!(dest, bc, Val(L))
end

function chunked_copyto!(dest::AbstractArray, bc::Broadcasted, ::Val{L}) where L
    style = backend_style(bc.style)
    (lowerable(bc) && !Base.has_offset_axes(dest)) || return unchunked_copyto!(dest, bc)
    target = chunk_target(dest, style, Val(L))
    target === nothing && return unchunked_copyto!(dest, bc)
    chunks, wrap = target

    n = size(dest, 1)
    chunk_axes = (Base.OneTo(n ÷ L), Base.tail(axes(dest))...)
    if spans(bc, n)
        copy_chunks!(chunks, style, wrap, lower(bc, Val(L), nothing), chunk_axes)
    else
        # some argument repeats along dimension 1, so the types depend on sizes
        copy_chunks!(chunks, style, wrap, lower(bc, Val(L), n), chunk_axes)
    end
    return dest
end

function copy_chunks!(chunks, style, wrap, lanes::Broadcasted, chunk_axes)
    f = wrap === identity ? lanes.f : wrap(lanes.f)
    return copyto!(chunks, Broadcast.instantiate(Broadcasted(style, f, lanes.args, chunk_axes)))
end

# Element by element on the backend of the parents, for a dense destination,
# and through a dense temporary for a NarrowArray
unchunked_copyto!(dest::AbstractArray, bc::Broadcasted) = copyto!(dest, backend(bc))
function unchunked_copyto!(dest::NarrowArray{T,N,L}, bc::Broadcasted) where {T,N,L}
    dense = similar(parent(dest), T, size(dest))
    copyto!(dense, bc)
    GC.@preserve dense parent(dest) .= NVector{T,L}.(dense_chunks(Val(L), dense))
    return dest
end

# `map` over arrays of the same axes is a broadcast, and takes its chunks, its
# result type and its backend. Base's `map` pairs values in iteration order and
# truncates vectors to the shortest, which a packed result could not hold in
# whole chunks, so arguments of other axes are a `DimensionMismatch`, as they
# are in Base for more than one dimension. Arguments of other dimensionalities
# keep Base's `map`, which zips them into a vector.
function Base.map(f::F, A::NarrowArray{<:Any,N}, Bs::AbstractArray{<:Any,N}...) where {F,N}
    for B in Bs
        axes(B) == axes(A) || throw(DimensionMismatch(
            "map over a NarrowArray needs arguments of the same axes, got $(axes(A)) and $(axes(B))"))
    end
    return broadcast(f, A, Bs...)
end

# With a `StaticArray` second, StaticArrays' `map`, whose result has a static size
Base.map(f::F, A::NarrowArray, B::StaticArray, Cs::AbstractArray...) where F =
    invoke(map, Tuple{F,AbstractArray,StaticArray,Vararg{AbstractArray}}, f, A, B, Cs...)

# Into a NarrowArray, a broadcast when every axis matches, which also handles
# arguments that share memory with `dest`, and Base's `map!` otherwise
function Base.map!(f::F, dest::NarrowArray{<:Any,N}, A::AbstractArray{<:Any,N},
                   Bs::AbstractArray{<:Any,N}...) where {F,N}
    all(X -> axes(X) == axes(dest), (A, Bs...)) || return invoke(map!,
        Tuple{Any,AbstractArray,AbstractArray,Vararg{AbstractArray}}, f, dest, A, Bs...)
    return broadcast!(f, dest, A, Bs...)
end
