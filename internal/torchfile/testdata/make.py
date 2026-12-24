# Writes the test files with PyTorch: python make.py (in this folder).
import collections, torch
torch.manual_seed(0)
base = torch.arange(12, dtype=torch.float32).reshape(3, 4) / 4
state = collections.OrderedDict()
state["f32"] = base
state["f16"] = base.half()
state["bf16"] = base.bfloat16()
state["f64"] = base.double()
state["i64"] = torch.arange(5)
state["i32"] = torch.arange(5, dtype=torch.int32) - 2
state["i16"] = torch.arange(3, dtype=torch.int16)
state["i8"] = torch.tensor([-3, 4], dtype=torch.int8)
state["u8"] = torch.tensor([200, 7], dtype=torch.uint8)
state["bool"] = torch.tensor([True, False])
state["transposed"] = base.t()          # strides (1, 4)
state["part"] = base[1:, 2:]            # an offset into the storage
state["shared"] = base                  # the same storage twice
state["scalar"] = torch.tensor(2.5)
state["param"] = torch.nn.Parameter(base[0])
state["not a tensor"] = 3
torch.save(state, "state.pt")
torch.save(state, "state_v2.pt", pickle_protocol=4)
