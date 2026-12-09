"""The OAK on-device lane UNet, run on the PC for the simulated camera (no torch needed).

The real car runs the user's line-extraction UNet (trained in PyTorch, converted to a
Myriad blob) inside the OAK: ColorCamera.preview stretched to 224x128, planar RGB U8
(scale 1/255 in the blob) -> sigmoid map -> camera_node marks `prob < 0.9` as lane
(nn_lane_is_low) and publishes /oak/nn/lane_mask (mono8, 255 = lane). The simulator
does the same with the pre-conversion checkpoint:

    sim_lane_unet_build "Line extraction_UNet.pt" [out.onnx]     # once, writes an ONNX file
    LaneUNet(onnx).mask(bgr_1280x720)                             # per frame, OpenCV DNN

The checkpoint is read with a restricted unpickler (only OrderedDict and plain tensors
are allowed, nothing from the file is executed). Layout (from the state_dict):
  enc1 DW3x3+PW(3->64)+BN+ReLU, pool, enc2 (64->128), pool, bottleneck (128->256),
  up2 ConvT2x2 (256->128) ++ enc2 -> dec2 (256->128), up1 ConvT2x2 (128->64) ++ enc1
  -> dec1 (128->64), final 1x1 (64->1), sigmoid.
The concatenation order (upsampled first, skip second), RGB input scaled to 0..1 and
"lane = low output" were confirmed on real-car frames (sensors_20261002_121151_rgb.mp4):
the input statistics match the first BatchNorm's running mean/var, and the other
concatenation order produces a checkerboard instead of the tape lines.
"""
import collections
import pickle
import struct
import sys
import zipfile

import numpy as np

BLOCKS = ('enc1', 'enc2', 'bottleneck', 'dec2', 'dec1')
NN_WIDTH, NN_HEIGHT = 224, 128
_DTYPES = {'FloatStorage': np.float32, 'LongStorage': np.int64, 'HalfStorage': np.float16,
           'DoubleStorage': np.float64, 'IntStorage': np.int32}


# ---- checkpoint (restricted) ---------------------------------------------------------------
class _StorageType:
    def __init__(self, name):
        self.name = name


def _rebuild_tensor_v2(storage, offset, size, stride, requires_grad=False, hooks=None, metadata=None):
    arr, = storage
    if not size:
        return arr[offset:offset + 1].reshape(()).copy()
    view = np.lib.stride_tricks.as_strided(arr[offset:], shape=tuple(size),
                                           strides=tuple(s * arr.itemsize for s in stride))
    return view.copy()


def read_state_dict(path):
    """model_state_dict of a torch checkpoint as {name: numpy array}, without torch and without
    executing anything from the file (unknown pickle globals raise UnpicklingError)."""
    with zipfile.ZipFile(path) as z:
        pkl = [n for n in z.namelist() if n.endswith('data.pkl')]
        if len(pkl) != 1:
            raise ValueError('not a torch zip checkpoint')
        prefix = pkl[0][:-len('data.pkl')]

        class Restricted(pickle.Unpickler):
            def find_class(self, module, name):
                if (module, name) == ('collections', 'OrderedDict'):
                    return collections.OrderedDict
                if (module, name) == ('torch._utils', '_rebuild_tensor_v2'):
                    return _rebuild_tensor_v2
                if module == 'torch' and name in _DTYPES:
                    return _StorageType(name)
                raise pickle.UnpicklingError(f'blocked global {module}.{name}')

            def persistent_load(self, pid):
                kind, storage_type, key, _location, _numel = pid
                if kind != 'storage':
                    raise pickle.UnpicklingError('unexpected persistent id')
                raw = z.read(f'{prefix}data/{key}')
                return (np.frombuffer(raw, dtype=_DTYPES[storage_type.name]).copy(),)

        with z.open(pkl[0]) as handle:
            ckpt = Restricted(handle).load()
    sd = ckpt.get('model_state_dict', ckpt) if isinstance(ckpt, dict) else None
    if not isinstance(sd, dict):
        raise ValueError('checkpoint has no state_dict')
    return {k: np.asarray(v) for k, v in sd.items()}


def fold(sd, eps=1e-5):
    """Per block: depthwise (W, b) and pointwise (W, b) with the BatchNorm folded in."""
    out = {}
    for name in BLOCKS:
        dw_w = sd[f'{name}.depthwise.weight'].astype(np.float32)               # (C,1,3,3)
        dw_b = sd[f'{name}.depthwise.bias'].astype(np.float32)
        scale = sd[f'{name}.bn.weight'] / np.sqrt(sd[f'{name}.bn.running_var'] + eps)
        pw_w = sd[f'{name}.pointwise.weight'] * scale[:, None, None, None]     # (Cout,Cin,1,1)
        pw_b = (sd[f'{name}.pointwise.bias'] - sd[f'{name}.bn.running_mean']) * scale + sd[f'{name}.bn.bias']
        out[name] = (dw_w, dw_b, pw_w.astype(np.float32), pw_b.astype(np.float32))
    for name in ('up2', 'up1'):
        out[name] = (sd[f'{name}.weight'].astype(np.float32), sd[f'{name}.bias'].astype(np.float32))
    out['final'] = (sd['final_conv.weight'].astype(np.float32), sd['final_conv.bias'].astype(np.float32))
    return out


# ---- minimal ONNX writer (protobuf encoding by hand; no onnx package needed) --------------
def _varint(n):
    n &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _key(field, wire):
    return _varint((field << 3) | wire)


def _f_int(field, n):
    return _key(field, 0) + _varint(int(n))


def _f_bytes(field, data):
    data = data.encode() if isinstance(data, str) else bytes(data)
    return _key(field, 2) + _varint(len(data)) + data


def _f_float(field, x):
    return _key(field, 5) + struct.pack('<f', float(x))


def _attr_int(name, value):
    return _f_bytes(1, name) + _f_int(20, 2) + _f_int(3, value)                    # type INT


def _attr_ints(name, values):
    return _f_bytes(1, name) + _f_int(20, 7) + b''.join(_f_int(8, v) for v in values)   # type INTS


def _attr_float(name, value):
    return _f_bytes(1, name) + _f_int(20, 1) + _f_float(2, value)                 # type FLOAT


def _node(op, inputs, outputs, name, attrs=()):
    msg = b''.join(_f_bytes(1, i) for i in inputs) + b''.join(_f_bytes(2, o) for o in outputs)
    msg += _f_bytes(3, name) + _f_bytes(4, op) + b''.join(_f_bytes(5, a) for a in attrs)
    return msg


def _tensor(name, array):
    a = np.ascontiguousarray(array, dtype=np.float32)
    return (b''.join(_f_int(1, d) for d in a.shape) + _f_int(2, 1) + _f_bytes(8, name)
            + _f_bytes(9, a.astype('<f4').tobytes()))


def _value_info(name, shape):
    dims = b''.join(_f_bytes(1, _f_int(1, d)) for d in shape)
    tensor_type = _f_int(1, 1) + _f_bytes(2, dims)
    return _f_bytes(1, name) + _f_bytes(2, _f_bytes(1, tensor_type))


def onnx_bytes(sd, width=NN_WIDTH, height=NN_HEIGHT):
    """ONNX (opset 11) of the UNet: input 'input' (1,3,H,W) RGB 0..1, output 'prob' (1,1,H,W) sigmoid."""
    if width % 4 or height % 4:
        raise ValueError('input size must be divisible by 4')
    f = fold(sd)
    nodes, inits = [], []

    def add_init(name, arr):
        inits.append(_tensor(name, arr))
        return name

    def block(name, x):
        dw_w, dw_b, pw_w, pw_b = f[name]
        c = dw_w.shape[0]
        nodes.append(_node('Conv', [x, add_init(f'{name}.dw.w', dw_w), add_init(f'{name}.dw.b', dw_b)], [f'{name}.dw'],
                           f'{name}.dw', [_attr_int('group', c), _attr_ints('kernel_shape', [3, 3]),
                                          _attr_ints('pads', [1, 1, 1, 1]), _attr_ints('strides', [1, 1])]))
        nodes.append(_node('Conv', [f'{name}.dw', add_init(f'{name}.pw.w', pw_w), add_init(f'{name}.pw.b', pw_b)],
                           [f'{name}.pw'], f'{name}.pw', [_attr_ints('kernel_shape', [1, 1])]))
        nodes.append(_node('Relu', [f'{name}.pw'], [name], f'{name}.relu'))
        return name

    def pool(x, name):
        nodes.append(_node('MaxPool', [x], [name], name, [_attr_ints('kernel_shape', [2, 2]), _attr_ints('strides', [2, 2])]))
        return name

    def up(name, x):
        w, b = f[name]
        nodes.append(_node('ConvTranspose', [x, add_init(f'{name}.w', w), add_init(f'{name}.b', b)], [name], name,
                           [_attr_ints('kernel_shape', [2, 2]), _attr_ints('strides', [2, 2])]))
        return name

    def cat(a, b, name):
        nodes.append(_node('Concat', [a, b], [name], name, [_attr_int('axis', 1)]))
        return name

    e1 = block('enc1', 'input')
    e2 = block('enc2', pool(e1, 'pool1'))
    bn = block('bottleneck', pool(e2, 'pool2'))
    d2 = block('dec2', cat(up('up2', bn), e2, 'cat2'))
    d1 = block('dec1', cat(up('up1', d2), e1, 'cat1'))
    fw, fb = f['final']
    nodes.append(_node('Conv', [d1, add_init('final.w', fw), add_init('final.b', fb)], ['logit'], 'final',
                       [_attr_ints('kernel_shape', [1, 1])]))
    nodes.append(_node('Sigmoid', ['logit'], ['prob'], 'sigmoid'))
    graph = (b''.join(_f_bytes(1, n) for n in nodes) + _f_bytes(2, 'line_extraction_unet')
             + b''.join(_f_bytes(5, t) for t in inits)
             + _f_bytes(11, _value_info('input', [1, 3, height, width]))
             + _f_bytes(12, _value_info('prob', [1, 1, height, width])))
    opset = _f_bytes(1, '') + _f_int(2, 11)
    return _f_int(1, 7) + _f_bytes(2, 'f1tenth_sim_sensors.lane_unet') + _f_bytes(7, graph) + _f_bytes(8, opset)


# ---- numpy reference (tests; slow with the reference BLAS of the system numpy) ------------
class UNetReference:
    def __init__(self, sd):
        self.f = fold(sd)

    @staticmethod
    def _dw(x, w, b):
        import cv2
        out = np.empty_like(x)
        for c in range(x.shape[0]):
            out[c] = cv2.filter2D(x[c], -1, w[c, 0], borderType=cv2.BORDER_CONSTANT) + b[c]
        return out

    def _block(self, name, x):
        dw_w, dw_b, pw_w, pw_b = self.f[name]
        y = self._dw(x, dw_w, dw_b)
        c, h, w = y.shape
        y = pw_w[:, :, 0, 0] @ y.reshape(c, h * w) + pw_b[:, None]
        return np.maximum(y, 0.0).reshape(-1, h, w)

    @staticmethod
    def _pool(x):
        c, h, w = x.shape
        return x.reshape(c, h // 2, 2, w // 2, 2).max(axis=(2, 4))

    def _up(self, name, x):
        wt, b = self.f[name]
        c, h, w = x.shape
        cout = wt.shape[1]
        y = wt.reshape(c, cout * 4).T @ x.reshape(c, h * w)
        return y.reshape(cout, 2, 2, h, w).transpose(0, 3, 1, 4, 2).reshape(cout, 2 * h, 2 * w) + b[:, None, None]

    def prob(self, chw):
        e1 = self._block('enc1', chw)
        e2 = self._block('enc2', self._pool(e1))
        bn = self._block('bottleneck', self._pool(e2))
        d2 = self._block('dec2', np.concatenate((self._up('up2', bn), e2)))
        d1 = self._block('dec1', np.concatenate((self._up('up1', d2), e1)))
        fw, fb = self.f['final']
        c, h, w = d1.shape
        logit = (fw[:, :, 0, 0] @ d1.reshape(c, h * w) + fb[:, None]).reshape(h, w)
        return 1.0 / (1.0 + np.exp(-logit))


# ---- runtime ---------------------------------------------------------------------------
def preview_input(bgr, width=NN_WIDTH, height=NN_HEIGHT):
    """OAK preview for the NN: the full frame stretched (keep-aspect off) to width x height, RGB, 0..1, NCHW."""
    import cv2
    return cv2.dnn.blobFromImage(bgr, scalefactor=1.0 / 255.0, size=(width, height), swapRB=True, crop=False)


class LaneUNet:
    def __init__(self, onnx_path, width=NN_WIDTH, height=NN_HEIGHT, threshold=0.9, lane_is_low=True, threads=2):
        import cv2
        cv2.setNumThreads(max(1, int(threads)))
        self.net = cv2.dnn.readNetFromONNX(str(onnx_path))
        self.width, self.height = int(width), int(height)
        self.threshold, self.lane_is_low = float(threshold), bool(lane_is_low)

    def prob(self, bgr):
        self.net.setInput(preview_input(bgr, self.width, self.height))
        return self.net.forward().reshape(self.height, self.width)

    def mask(self, bgr):
        """camera_node's op.lane_mask on the network output: uint8 0/255, 255 = lane."""
        p = self.prob(bgr)
        lane = p < self.threshold if self.lane_is_low else p > self.threshold
        return lane.astype(np.uint8) * 255


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print('usage: sim_lane_unet_build <checkpoint.pt> [out.onnx] [width height]')
        return 2
    src = argv[0]
    out = argv[1] if len(argv) > 1 else 'lane_unet.onnx'
    width, height = (int(argv[2]), int(argv[3])) if len(argv) > 3 else (NN_WIDTH, NN_HEIGHT)
    sd = read_state_dict(src)
    data = onnx_bytes(sd, width, height)
    with open(out, 'wb') as handle:
        handle.write(data)
    # self-check: OpenCV DNN vs the numpy reference on a random input
    rng = np.random.default_rng(0)
    x = rng.random((3, height, width), dtype=np.float32)
    import cv2
    net = cv2.dnn.readNetFromONNX(out)
    net.setInput(x[None])
    got = net.forward().reshape(height, width)
    ref = UNetReference(sd).prob(x)
    err = float(np.abs(got - ref).max())
    print(f'wrote {out} ({len(data)} bytes, input 1x3x{height}x{width}); OpenCV DNN vs numpy max |diff| {err:.2e}')
    return 0 if err < 1e-3 else 1


if __name__ == '__main__':
    sys.exit(main())
