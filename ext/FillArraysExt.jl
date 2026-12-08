module FillArraysExt

import BitPacking
using BitPacking: NarrowArray, Adapt
using FillArrays: AbstractFill, getindex_value

# FillArrays reduces any array and a fill by closing over the fill's value, and
# BitPacking reduces a NarrowArray and any arrays, so with both a call would be
# ambiguous. A NarrowArray first closes over the value too, as FillArrays does,
# so that the fill is never read: on a GPU it has no backend of its own. Arrays
# of other shapes take BitPacking's dense path, which zips them as Base does.
function Base.mapreduce(f::F, op::Op, A::NarrowArray, B::AbstractFill, Cs::AbstractArray...;
                        dims=:, init=BitPacking.NoInit()) where {F,Op}
    BitPacking.same_axes(axes(A), (B, Cs...)) ||
        return BitPacking.mapreduce_narrow(f, op, A, (B, Cs...), dims, init)
    return BitPacking.mapreduce_narrow(WithSecond(f, getindex_value(B)), op, A, Cs, dims, init)
end

# `f` with `value` as its second argument
struct WithSecond{F,V}
    f::F
    value::V
end

@inline (g::WithSecond)(a, cs...) = g.f(a, g.value, cs...)

Adapt.adapt_structure(to, g::WithSecond) = WithSecond(Adapt.adapt(to, g.f), g.value)

end
