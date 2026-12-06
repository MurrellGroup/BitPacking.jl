# Tests for the cuTile extension, run by `test/runtests.jl` when
# `BITPACKING_TEST_CUTILE=true` has set up the environment they need.
#
# The shape tests run anywhere. The codegen tests stop at `code_tiled`, which
# emits Tile IR for an explicit `sm_arch` without touching a device, but needs a
# Tile IR disassembler; the device tests need a GPU. Packed narrow floats in
# kernels are tested downstream, in Microscaling.jl.

using BitPacking
using Test

import cuTile as ct
import CUDACore
using CUDACore: CuArray, @cuda

# The extension rescales dimension 1 by the values per byte and reinterprets
# byte tiles as the element type. The shape logic is tested with stand-in
# types, which need only a `bitwidth`. Kernels are tested with a byte-wide
# element type: reinterpreting a byte tile as a narrow float, which `pack` and
# `unpack` do in Tile IR, is cuTile's to support, and needs that type's Tile IR
# dtype, which a package such as Microfloats provides.
primitive type TileFloat4 8 end
primitive type TileFloat6 8 end
BitPacking.bitwidth(::Type{TileFloat4}) = 4
BitPacking.bitwidth(::Type{TileFloat6}) = 6
const FP4 = TileFloat4
fp4(x::UInt8) = BitPacking.from_raw_bits(FP4, x)

const ext = Base.get_extension(BitPacking, :cuTileExt)
@assert !isnothing(ext)

const ReinterpretTileArray = ext.ReinterpretTileArray

# A `TileArray` of the given element type and size, standing in for what
# `Adapt.adapt(ct.KernelAdaptor(), arr)` produces for a device-backed array.
# Nothing here dereferences the pointer: the tests only exercise the wrapper's
# shape logic and the IR emitted for its type.
function tile_array(::Type{T}, sizes::Dims{N}) where {T,N}
    strides = ntuple(i -> prod(sizes[1:i-1]; init=1), Val(N))
    return ct.TileArray(Ptr{T}(0), Int32.(sizes), Int32.(strides))
end

# The packed form: `sizes` counts stored bytes, and the logical size follows from
# `bitwidth(T)`, as it does for the adapted `NarrowArray`.
narrow_tile_array(::Type{T}, sizes::Dims) where T =
    ReinterpretTileArray{T,length(sizes),typeof(tile_array(UInt8, sizes))}(tile_array(UInt8, sizes))

@testset "cuTileExt" begin

    @testset "ReinterpretTileArray" begin
        arr = narrow_tile_array(FP4, (8,))

        # the `AbstractTileArray` supertype is what lets kernels take these
        # arguments without an `::Any` annotation
        @test arr isa ct.AbstractTileArray{FP4,1}
        @test eltype(arr) === FP4
        @test ndims(arr) == 1
        @test parent(arr) isa ct.TileArray{UInt8,1}

        # two 4-bit values per stored byte
        @test size(arr) == (16,)
        @test size(arr, 1) == 16
        @test size(parent(arr)) == (Int32(8),)

        # only the leading dimension is rescaled
        matrix = narrow_tile_array(FP4, (8, 4))
        @test size(matrix) == (16, 4)
        @test size(matrix, 1) == 16
        @test size(matrix, 2) == 4

        # the ratio follows `bitwidth`: 8 bits per byte, and byte-wide element
        # types are a plain pass-through
        @test size(narrow_tile_array(Bool, (8,))) == (64,)
        @test size(narrow_tile_array(Int8, (8,))) == (8,)

        # `NarrowArray` packs 6-bit values four to three bytes, but a tile view
        # rescales the leading dimension by whole bytes, so it has no shape here
        @test_throws ArgumentError narrow_tile_array(TileFloat6, (8,))
        @test_throws ArgumentError narrow_tile_array(Float32, (8,))
    end

    # Printing Tile IR takes the `tileirdisasm` of a CUDA 13.4 or newer toolkit,
    # which CUDA_Compiler_jll selects from the driver (JuliaGPU/cuTile.jl#362),
    # so a host without a GPU, such as CI, has none.
    ct.tileir_disassembler_available() ||
        @info "no Tile IR disassembler: skipping the cuTile codegen tests"
    ct.tileir_disassembler_available() && @testset "codegen" begin
        function copy_kernel(X, Y)
            i = ct.bid(1)
            ct.store(Y, i, ct.load(X, i, (32,)))
            return
        end

        function copy_kernel_2d(X, Y)
            i, j = ct.bid(1), ct.bid(2)
            ct.store(Y, (i, j), ct.load(X, (i, j), (32, 8)))
            return
        end

        # kernels can annotate the packed argument with the supertype the
        # extension hooks into
        function annotated_kernel(X::ct.AbstractTileArray, Y::ct.AbstractTileArray)
            i = ct.bid(1)
            ct.store(Y, i, ct.load(X, i, (32,)))
            return
        end

        tile_ir(f, argtypes) = sprint() do io
            ct.code_tiled(io, f, argtypes; sm_arch=v"10.0")
        end

        # `load` and `store` go through the byte parent, reinterpreted
        vector_arg = typeof(narrow_tile_array(Int8, (32,)))
        ir = tile_ir(copy_kernel, Tuple{vector_arg,vector_arg})
        @test contains(ir, "partition_view<tile=(32), tensor_view<?xi8")
        @test contains(ir, "-> tile<32xi8>")
        @test contains(tile_ir(annotated_kernel, Tuple{vector_arg,vector_arg}), "partition_view<tile=(32)")

        # Tile IR prints shapes with the leading Julia dimension last
        matrix_arg = typeof(narrow_tile_array(Int8, (32, 8)))
        ir_2d = tile_ir(copy_kernel_2d, Tuple{matrix_arg,matrix_arg})
        @test contains(ir_2d, "partition_view<tile=(8x32), tensor_view<?x?xi8")
    end

    # What the host tests cannot reach: adapting a device-backed `NarrowArray`,
    # and running the packed load/store against real memory.
    @testset "device" begin
        if CUDACore.functional()
            function copy_kernel!(X, Y)
                i = ct.bid(1)
                ct.store(Y, i, ct.load(X, i, (64,)))
                return
            end

            round_trip(src, dst) = Array(reinterpret(UInt8, parent(dst))) ==
                                   Array(reinterpret(UInt8, parent(src)))

            # Adapting a device-backed `NarrowArray` is the piece the host tests
            # cannot cover; it works on any device, packed element type or not.
            src = NarrowArray{FP4}(CuArray(fp4.(UInt8.(1:64) .% 0x10)))
            adapted = BitPacking.Adapt.adapt(ct.KernelAdaptor(), src)
            @test adapted isa ct.AbstractTileArray{FP4,1}
            @test size(adapted) == size(src) == (64,)
            @test parent(adapted) isa ct.TileArray{UInt8,1}
            @test size(parent(adapted)) == (Int32(32),)

            # the load/store round trip through the byte parent
            bytes_src = NarrowArray{Int8}(CuArray(Int8.(1:64)))
            bytes_dst = similar(bytes_src)
            @cuda backend=ct blocks=(1,) copy_kernel!(bytes_src, bytes_dst)
            CUDACore.synchronize()
            @test round_trip(bytes_src, bytes_dst)

            # Broadcasting a device array into a device-backed NarrowArray
            # packs on the device, rather than writing it element by element.
            values = CuArray(fp4.(UInt8.(1:64) .% 0x10))
            dest = similar(src)
            dest .= values
            @test Array(reinterpret(UInt8, parent(dest))) == Array(reinterpret(UInt8, parent(src)))
            bools = CuArray(rand(Bool, 64))
            bits_dest = similar(Narrow(Bool).(bools))
            bits_dest .= .!bools
            @test Array(copy(bits_dest)) == .!Array(bools)
            # unpacking gives a plain device array, allocated once
            @test copy(bits_dest) isa CuArray{Bool,1}
            @test UInt8.(bits_dest) isa CuArray{UInt8,1}
            @test CUDACore.@allocated(copy(bits_dest)) == 64
        else
            @info "no CUDA device: skipping the cuTile device tests"
        end
    end

end
