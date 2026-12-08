# JLArrays is GPUArrays' reference backend, on the CPU: a NarrowArray over a
# JLArray takes the paths a GPU array does (a broadcast style of its own,
# kernels rather than loops, `reinterpret` rather than pointers, no scalar
# indexing), so CI without a GPU tests them.
using JLArrays

# Base's `reinterpret` refuses arrays of a 24-bit primitive type: before Julia
# 1.14 its array stride is 4 bytes and its `sizeof` 3, and from 1.14 on it has
# unused bits. Its conversions go through raw bits.
primitive type JLUInt24 24 end
uint24(x::UInt32) = Core.Intrinsics.trunc_int(JLUInt24, x)

@testset "NarrowArray over JLArray" begin
    JLArrays.allowscalar(false)
    rng = Random.MersenneTwister(3)
    host(x::NarrowArray) = NarrowArray(Array(parent(x)))
    host(x::AbstractArray) = Array(x)

    xs = rand(rng, Bool, 16, 3)
    x = NarrowArray{Bool}(JLArray(xs))
    @test parent(x) isa JLArray
    @test copy(x) isa JLArray{Bool,2}
    @test Array(copy(x)) == xs
    @test host(Narrow(Bool).(JLArray(xs))) == xs

    # dense results on the backend
    @test UInt8.(x) isa JLArray{UInt8,2}
    @test Array(Float32.(x)) == Float32.(xs)
    @test Array(UInt8.(x) .+ JLArray(UInt8.(xs))) == 2 .* xs
    @test Array(x) isa Matrix{Bool}
    @test Array(x) == xs
    @test Array{UInt8}(x) == UInt8.(xs)
    # 24 bits in a 4-byte slot is narrow, so it is packed, in chunks of 1
    pick(b) = uint24(b ? 0x00abcdef : 0x00000000)
    @test pick.(x) isa NarrowMatrix{JLUInt24,1,<:JLArray}
    @test Array(pick.(x)) == pick.(xs)
    # a destination that cannot be viewed as runs of values
    picked = JLArray{JLUInt24}(undef, 16, 3)
    picked .= pick.(x)
    @test Array(picked) == pick.(xs)
    @test contains(sprint(show, x), "Bool[")

    # narrow results stay packed, on the backend, whatever the argument order
    f4 = float4.(rand(rng, 0x00:0x0f, 16, 3))
    narrow = NarrowArray{Float4_E2M1FN}(JLArray(f4))
    @test (.!x) isa NarrowMatrix{Bool,8,<:JLArray}
    @test host(.!x) == .!xs
    high(v) = bits(v) > 0x07
    @test high.(narrow) .& x isa NarrowMatrix{Bool,8,<:JLArray}
    @test x .& high.(narrow) isa NarrowMatrix{Bool,8,<:JLArray}
    @test host(high.(narrow) .& x) == host(x .& high.(narrow)) == high.(f4) .& xs
    @test high.(narrow) isa JLArray{Bool,2}

    # into a NarrowArray, from NarrowArrays and dense arrays
    dense = rand(rng, 0x00:0x0f, 16, 3)
    dest = similar(narrow)
    @test parent(dest) isa JLArray
    dest .= float4.(bits.(narrow) .⊻ JLArray(dense))
    @test bits.(host(dest)) == bits.(f4) .⊻ dense
    bool_dest = similar(x)
    bool_dest .= JLArray(dense) .> 0x07
    @test host(bool_dest) == (dense .> 0x07)
    bool_dest .= .!bool_dest
    @test host(bool_dest) == (dense .<= 0x07)

    # whole-chunk operations
    fill!(dest, float4(0x05))
    @test all(==(0x05), bits.(host(dest)))
    copyto!(dest, narrow)
    @test host(dest) == f4
    @test parent(vec(narrow)) isa JLArray
    @test host(reshape(narrow, 8, 6)) == reshape(f4, 8, 6)
    @test host(view(narrow, :, 2:3)) == f4[:, 2:3]

    # reductions, on the backend
    @test count(x) === count(xs) && count(x; init=2) === count(xs) + 2
    @test count(NarrowArray{Bool,2,16}(JLArray(xs))) === count(xs)
    @test sum(v -> Int(bits(v)), narrow) === sum(v -> Int(bits(v)), f4)
    @test maximum(v -> bits(v), narrow) === maximum(bits, f4)
    @test any(x) === any(xs) && all(x) === all(xs)
    @test any(high, narrow) === any(high, f4)
    @test Array(count(x; dims=2)) == count(xs; dims=2)
    @test Array(count(x; dims=1)) == count(xs; dims=1) && count(x; dims=1) isa JLArray
    @test Array(sum(v -> Int(bits(v)), narrow; dims=1, init=4)) == sum(v -> Int(bits(v)), f4; dims=1, init=4)
    @test Array(maximum(bits, narrow; dims=(1, 2))) == maximum(bits, f4; dims=(1, 2))
    @test Array(extrema(v -> bits(v), narrow; dims=1)) == extrema(bits, f4; dims=1)
    @test (x == NarrowArray{Bool}(JLArray(xs))) === true
    @test (x == .!x) === false
    @test (narrow == JLArray(f4)) === (JLArray(f4) == narrow) === true
    @test isequal(narrow, NarrowArray{Float4_E2M1FN,2,4}(JLArray(f4)))
    # with fills, whose value is closed over rather than read on the backend
    @test (x == Fill(true, size(xs))) === (Fill(true, size(xs)) == x) === all(xs)
    @test mapreduce(&, +, x, Fill(true, size(xs))) === count(xs)

    # `map` as a broadcast, on the backend
    @test map(!, x) isa NarrowMatrix{Bool,8,<:JLArray}
    @test host(map(&, x, NarrowArray{Bool}(JLArray(.!xs)))) == falses(size(xs))
    @test host(map(v -> Int(bits(v)), narrow)) == Int.(bits.(f4))
    map!(!, bool_dest, x)
    @test host(bool_dest) == .!xs

    # elements whose conversions go through raw bits
    w = uint24.(rand(rng, UInt32, 8, 2))
    wide = NarrowArray{JLUInt24}(JLArray(w))
    @test Array(copy(wide)) == w
    @test host(Narrow(JLUInt24).(JLArray(w))) == w
end
