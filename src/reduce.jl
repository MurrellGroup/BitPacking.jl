# Reductions over NarrowArrays run over whole chunks, as broadcasts do. A
# reduction of the whole array lowers `f` applied to the arguments as a
# broadcast does, folds the `L` lanes of each chunk with `op`, and hands the
# reduction over chunks to the backend: Base's pairwise reduction on the CPU,
# a reduction kernel on a GPU. A reduction along `dims` that include dimension
# 1 folds the values of each chunk of the parent into one, and the backend
# reduces the parent along `dims`; other reductions along `dims` unpack into a
# dense array on the backend first, and reduce that along `dims` there.
#
# Base reduces element by element, which reads each chunk once per value, and
# on a GPU indexes the parent one value at a time. `any`, `all`, `count`, `==`
# and `isequal` are element loops in Base rather than `mapreduce`, and are
# routed here too. Like reductions of GPU arrays, they do not stop early.

const NoInit = Base._InitialValue

# `op` over the values of one chunk, from the first to the last
struct FoldLanes{F,Op}
    f::F
    op::Op
end

@inline (m::FoldLanes)(xs...) = fold(m.op, m.f(xs...).values...)

@inline fold(op, x) = x
@inline fold(op, x, y, rest...) = fold(op, op(x, y), rest...)

Adapt.adapt_structure(to, m::FoldLanes) = FoldLanes(Adapt.adapt(to, m.f), Adapt.adapt(to, m.op))

# `f` and `op` are type parameters, since Julia does not specialize on functions
# that a method only passes on
Base.mapreduce(f::F, op::Op, A::NarrowArray, Bs::AbstractArray...;
               dims=:, init=NoInit()) where {F,Op} =
    mapreduce_narrow(f, op, A, Bs, dims, init)

function mapreduce_narrow(f::F, op::Op, A::NarrowArray, Bs::Tuple, dims, init) where {F,Op}
    # Base zips arrays of different shapes in iteration order, so they, and
    # empty arrays, which have no chunks, take its path, unpacked
    (isempty(A) || !same_axes(axes(A), Bs)) &&
        return mapreduce_dense(f, op, (A, Bs...), dims, init)
    dims isa Colon || return mapreduce_dims(f, op, A, Bs, dims, init)
    # vectors, which every backend reduces linearly, since the order of the
    # values is all that a reduction of the whole array keeps
    return mapreduce_chunks(f, op, map(vec, (A, Bs...)), init, chunk_length_val(A))
end

chunk_length_val(::NarrowArray{<:Any,<:Any,L}) where L = Val(L)

same_axes(ax, ::Tuple{}) = true
same_axes(ax, Bs::Tuple) = axes(first(Bs)) == ax && same_axes(ax, Base.tail(Bs))

function mapreduce_chunks(f::F, op::Op, args::Tuple, init, ::Val{L}) where {F,Op,L}
    bc = Broadcast.instantiate(Broadcast.broadcasted(f, args...))
    lowerable(bc) || return mapreduce_dense(f, op, args, :, init)
    lanes = lower(bc, Val(L), nothing)
    chunk_axes = (Base.OneTo(length(first(args)) ÷ L),)
    style = backend_style(bc.style)
    folded = Broadcast.instantiate(Broadcasted(style, FoldLanes(lanes.f, op), lanes.args, chunk_axes))
    return reduce_backend(op, folded, init)
end

# `op` over `f` of the values of one chunk
struct FoldChunk{F,Op}
    f::F
    op::Op
end

@inline (g::FoldChunk)(chunk) = fold(g.op, map(g.f, Tuple(chunk))...)

Adapt.adapt_structure(to, g::FoldChunk) = FoldChunk(Adapt.adapt(to, g.f), Adapt.adapt(to, g.op))

# Along `dims` that include dimension 1, each chunk lies in one slice of the
# result, so its values fold into one, and the backend reduces the chunks with
# `op` and `init` as it would reduce values. Base's `extrema` relies on its own
# mapping reaching the backend, so it takes the dense path, as do reductions
# that keep dimension 1, whose chunks span slices, and those of several arrays.
mapreduce_dims(f::F, op::Op, A::NarrowArray, ::Tuple{}, dims, init) where {F,Op} =
    1 in dims && !(f isa Base.ExtremaMap) ? mapreduce_parent(FoldChunk(f, op), op, parent(A), dims, init) :
                                            mapreduce_dense(f, op, (A,), dims, init)
mapreduce_dims(f::F, op::Op, A::NarrowArray, Bs::Tuple, dims, init) where {F,Op} =
    mapreduce_dense(f, op, (A, Bs...), dims, init)

function mapreduce_parent(g::G, op::Op, chunks::AbstractArray, dims, init) where {G,Op}
    # Base starts a reduction along `dims` from `zero` of the element type,
    # which for chunks would need `zero` of the narrow type, so on the CPU it
    # reduces the folded values of the chunks, lazily
    if Broadcast.BroadcastStyle(typeof(chunks)) isa Broadcast.DefaultArrayStyle
        chunks = FoldedChunks(g, chunks)
        g = identity
    end
    return init isa NoInit ? mapreduce(g, op, chunks; dims) : mapreduce(g, op, chunks; dims, init)
end

# `g` of each chunk, as an array of the values `g` returns
struct FoldedChunks{R,N,G,A<:AbstractArray{<:Any,N}} <: AbstractArray{R,N}
    g::G
    chunks::A
end

FoldedChunks(g::G, chunks::AbstractArray{C,N}) where {G,C,N} =
    FoldedChunks{Base.promote_op(g, C),N,G,typeof(chunks)}(g, chunks)

Base.size(x::FoldedChunks) = size(x.chunks)
Base.IndexStyle(::Type{<:FoldedChunks{<:Any,<:Any,<:Any,A}}) where A = IndexStyle(A)
Base.@propagate_inbounds Base.getindex(x::FoldedChunks, i::Int) = x.g(x.chunks[i])
Base.@propagate_inbounds Base.getindex(x::FoldedChunks{<:Any,N}, i::Vararg{Int,N}) where N =
    x.g(x.chunks[i...])

# A broadcast with at least one element, reduced by its backend. Base reduces
# with `init` sequentially, so on the CPU it is applied once afterwards, as
# `count` applies it; other backends take it as the neutral element, which they
# may not know for `op`.
function reduce_backend(op::Op, bc::Broadcasted, init) where Op
    init isa NoInit && return reduce(op, bc)
    bc.style isa Broadcast.DefaultArrayStyle && return op(init, reduce(op, bc))
    return reduce(op, bc; init)
end

# The NarrowArrays unpacked on their backends, and reduced there with `f` as
# it is, which Base's reductions along `dims` rely on (`extrema` passes its
# own mapping, for example)
mapreduce_dense(f::F, op::Op, args::Tuple, dims, init) where {F,Op} =
    init isa NoInit ? mapreduce(f, op, map(unpack, args)...; dims) :
                      mapreduce(f, op, map(unpack, args)...; dims, init)

unpack(x::NarrowArray) = copy(x)
unpack(x) = x

# `f` checked to return a `Bool`, and a `Predicate` also `missing`, which `|`
# and `&` propagate as `any`, `all` and `==` do in Base
struct Boolean{F}
    f::F
end
struct Predicate{F}
    f::F
end

@inline (p::Boolean)(xs...) = p.f(xs...)::Bool
@inline (p::Predicate)(xs...) = p.f(xs...)::Union{Bool,Missing}

Adapt.adapt_structure(to, p::Boolean) = Boolean(Adapt.adapt(to, p.f))
Adapt.adapt_structure(to, p::Predicate) = Predicate(Adapt.adapt(to, p.f))

Base._any(f::F, A::NarrowArray, ::Colon) where F = mapreduce(Predicate(f), |, A; init=false)
Base._all(f::F, A::NarrowArray, ::Colon) where F = mapreduce(Predicate(f), &, A; init=true)
# `init` is added once, as Base does, rather than taken as a neutral element
Base._count(f::F, A::NarrowArray, ::Colon, init) where F =
    Base.add_sum(init, mapreduce(Boolean(f), Base.add_sum, A; init=0))

# `Bool` values are equal when their bits are, so as for a `BitArray`, `count`
# and `==` read the bits of whole chunks. Chunks of a NarrowArray hold whole
# bytes, so they have no spare bits.
const BoolChunks{N,L} = NarrowArray{Bool,N,L}

struct CountOnes end
@inline (::CountOnes)(chunk) = count_ones(raw_bits(chunk))
struct EqualBits end
@inline (::EqualBits)(a, b) = raw_bits(a) == raw_bits(b)

function Base._count(::typeof(identity), A::BoolChunks, ::Colon, init)
    isempty(A) && return Base.add_sum(init, 0)
    chunks = parent(A)
    chunks isa Array && return Base.add_sum(init, count_ones_words(chunks))
    bc = Broadcast.instantiate(Broadcast.broadcasted(CountOnes(), vec(chunks)))
    return Base.add_sum(init, reduce_backend(+, bc, NoInit()))
end

# The bytes of an `Array` counted in 64-bit words, as `BitArray` counts them
function count_ones_words(chunks::Array)
    nbytes = sizeof(chunks)
    nwords = nbytes ÷ 8
    GC.@preserve chunks begin
        bytes = Ptr{UInt8}(pointer(chunks))
        words = unsafe_wrap(Array, Ptr{UInt64}(bytes), nwords)
        n = nwords == 0 ? 0 : sum(count_ones, words)
        for i in 8nwords+1:nbytes
            n += count_ones(unsafe_load(bytes, i))
        end
    end
    return n
end

function equal_bits(A::BoolChunks{N,L}, B::BoolChunks{N,L}) where {N,L}
    axes(A) == axes(B) || return false
    isempty(A) && return true
    bc = Broadcast.instantiate(Broadcast.broadcasted(EqualBits(), vec(parent(A)), vec(parent(B))))
    return reduce_backend(&, bc, true)
end

# `f` with its two arguments swapped, for a NarrowArray on the right
struct Flip{F}
    f::F
end

@inline (g::Flip)(x, y) = g.f(y, x)

Adapt.adapt_structure(to, g::Flip) = Flip(Adapt.adapt(to, g.f))

equal_values(eq::F, A::NarrowArray, B::AbstractArray) where F =
    axes(A) == axes(B) && mapreduce(eq, &, A, B; init=true)

Base.:(==)(A::NarrowArray, B::NarrowArray) = equal_values(Predicate(==), A, B)
Base.:(==)(A::BoolChunks{N,L}, B::BoolChunks{N,L}) where {N,L} = equal_bits(A, B)
Base.:(==)(A::NarrowArray, B::AbstractArray) = equal_values(Predicate(==), A, B)
Base.:(==)(A::AbstractArray, B::NarrowArray) = equal_values(Predicate(Flip(==)), B, A)

Base.isequal(A::NarrowArray, B::NarrowArray) = equal_values(Boolean(isequal), A, B)
Base.isequal(A::BoolChunks{N,L}, B::BoolChunks{N,L}) where {N,L} = equal_bits(A, B)
Base.isequal(A::NarrowArray, B::AbstractArray) = equal_values(Boolean(isequal), A, B)
Base.isequal(A::AbstractArray, B::NarrowArray) = equal_values(Boolean(Flip(isequal)), B, A)
