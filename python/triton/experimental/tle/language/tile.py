# flagtree tle
from typing import List, Tuple

from triton._C.libtriton import ir
import triton.language.core as tl
from triton.language.core import tensor

__all__ = [
    "tensor_view_type",
    "tensor_view",
]


class tensor_view_type(tl.base_type):
    """Type of an N-dimensional logical TensorView."""

    def __init__(self, element_ty: tl.dtype, rank: int, view_kind=None, tile=(), traversal_strides=(), sparse_dims=(),
                 padding_value="zero", bounds_check=False, shape=(), strides=()):
        self.element_ty = element_ty
        self.rank = rank
        self.view_kind = view_kind
        self.tile = tuple(tile)
        self.traversal_strides = tuple(traversal_strides)
        self.sparse_dims = tuple(sparse_dims)
        self.padding_value = padding_value
        self.bounds_check = bounds_check
        # Python-side logical geometry of the base view. Static integer entries
        # are kept; dynamic entries are None. The MLIR `tv.tensor_view` type
        # itself stays rank-based (`shape` dynamic) like the 3.5 frontend.
        self.shape = tuple(shape) if shape else ()
        self.strides = tuple(strides) if strides else ()

    def _unflatten_ir(self, handles: List[ir.value], cursor: int) -> Tuple["tensor_view", int]:
        return tensor_view(handles[cursor], self.element_ty, self.rank, self.view_kind, self.tile,
                           self.traversal_strides, self.sparse_dims, self.padding_value, self.bounds_check, self.shape,
                           self.strides), cursor + 1

    def _flatten_ir_types(self, builder: ir.builder, out: List[ir.type]) -> None:
        out.append(
            builder.get_tensor_view_ty(self.element_ty.to_ir(builder), self.rank, self.view_kind or "", self.tile,
                                       self.traversal_strides, self.sparse_dims, self.padding_value, self.bounds_check))

    def __str__(self) -> str:
        suffix = ("" if self.view_kind is None else f", {self.view_kind}, tile={self.tile}, "
                  f"padding={self.padding_value}, bounds_check={self.bounds_check}")
        return f"tensor_view<{self.element_ty}>[{self.rank}{suffix}]"

    def __eq__(self, other) -> bool:
        if type(other) is not type(self):
            return False
        return (self.element_ty == other.element_ty and self.rank == other.rank and self.view_kind == other.view_kind
                and self.tile == other.tile and self.traversal_strides == other.traversal_strides
                and self.sparse_dims == other.sparse_dims and self.padding_value == other.padding_value
                and self.bounds_check == other.bounds_check and self.shape == other.shape
                and self.strides == other.strides)

    def __ne__(self, other) -> bool:
        return not self.__eq__(other)

    def mangle(self) -> str:
        encoding = "B" if self.view_kind is None else self.view_kind.upper()

        def format_extents(extents):
            return "_".join("?" if value is None else str(value)
                            for value in extents)

        tile = "x".join(str(value) for value in self.tile)
        traversal = "x".join(str(value) for value in self.traversal_strides)
        sparse = "x".join(str(value) for value in self.sparse_dims)
        padding = self.padding_value.upper().replace("-", "N")
        check = "C" if self.bounds_check else "N"
        shape = format_extents(self.shape)
        strides = format_extents(self.strides)
        return (f"TV{self.element_ty.mangle()}R{self.rank}K{encoding}T{tile}"
                f"V{traversal}S{sparse}P{padding}{check}H{len(self.shape)}_"
                f"{shape}W{len(self.strides)}_{strides}")


class tensor_view(tl.base_value):
    """A logical tensor accessed by `tle.tile_load` and `tle.tile_store`."""

    def __init__(self, handle, element_ty: tl.dtype, rank: int, view_kind=None, tile=(), traversal_strides=(),
                 sparse_dims=(), padding_value="zero", bounds_check=False, shape=(), strides=()):
        """Internal constructor."""
        super().__init__()
        self.handle = handle
        self.type = tensor_view_type(element_ty, rank, view_kind, tile, traversal_strides, sparse_dims, padding_value,
                                     bounds_check, shape, strides)

    def _flatten_ir(self, handles: List[ir.value]) -> None:
        handles.append(self.handle)

    @property
    def dtype(self):
        return self.type.element_ty

    @property
    def rank(self):
        return self.type.rank

    @property
    def tile(self):
        return self.type.tile

    @property
    def shape(self):
        return self.type.shape

    @property
    def strides(self):
        return self.type.strides

    def __str__(self) -> str:
        return str(self.type)
