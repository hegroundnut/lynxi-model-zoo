import numpy as np
import tvm.ir
from tvm import relay
from tvm.relay.dataflow_pattern import *

# from tvm.relay import *
from tvm.relay.dataflow_pattern import is_op, is_tuple, wildcard, is_constant
from tvm.relay.transform import function_pass, do_runing, RelayOpCloner, CheckQuant, infer_shape, _ffi_api

class GetRelayOpParams:
    # keys 顺序需和算子接口参数顺序相同
    reduce_attrs_keys = ["axis", "keepdims", "exclude"]
    cast_attrs_keys = ["dtype"]
    transposr_attrs_keys = ["axes"]
    reshape_attrs_keys = ['newshape', 'reverse']
    take_attrs_keys = ['axis', 'mode', 'indices']
    layout_transform_attrs_keys = ['src_layout', 'dst_layout']
    variance_attrs_keys = ['axis', 'keepdims']
    strided_slice_attrs_keys = ['begin', 'end', 'strides']
    axis_attrs_keys = ['axis']
    tile_attrs_keys = ['reps']
    conv2d_attrs_keys = ['strides', 'padding', 'dilation', 'groups', 'channels', 'kernel_size', 'data_layout', 'kernel_layout', 'out_layout', 'out_dtype', 'is_depthwise']
    nn_maxpool2d_attrs_keys = ['pool_size', 'strides', 'padding', 'ceil_mode', 'layout']
    blank_attrs_keys = []
    squeeze_attrs_keys = ['axis']
    param_keys ={
        "cast" : cast_attrs_keys,
        "max" : reduce_attrs_keys,
        "mean" : reduce_attrs_keys,
        "sum" : reduce_attrs_keys,
        "transpose" : transposr_attrs_keys,
        "reshape" : reshape_attrs_keys,
        "take" : take_attrs_keys,
        "layout_transform" : layout_transform_attrs_keys,
        "variance" : variance_attrs_keys,
        "add" : blank_attrs_keys,
        "subtract" : blank_attrs_keys,
        "sqrt" : blank_attrs_keys,
        "divide" : blank_attrs_keys,
        "multiply" : blank_attrs_keys,
        "sigmoid" : blank_attrs_keys,
        "strided_slice" : strided_slice_attrs_keys,
        "concatenate" : axis_attrs_keys,
        "tile" : tile_attrs_keys,
        "expand_dims" : axis_attrs_keys,
        "nn.conv2d" : conv2d_attrs_keys,
        "nn.max_pool2d" : nn_maxpool2d_attrs_keys,
        "squeeze" : squeeze_attrs_keys,
        "less" : blank_attrs_keys,
    }
    function_dict = {
        "less" : "get_reduce_params",
        "squeeze" : "get_reduce_params",
        "cast" : "get_reduce_params",
        "max" : "get_reduce_params",
        "sum" : "get_reduce_params",
        "mean" : "get_reduce_params",
        "transpose" : "get_reduce_params",
        "reshape" : "get_reduce_params",
        "take" : "get_reduce_params",
        "layout_transform" : "get_reduce_params",
        "add" : "get_reduce_params",
        "subtract" : "get_reduce_params",
        "variance" : "get_reduce_params",
        "sqrt" : "get_reduce_params",
        "divide" : "get_reduce_params",
        "multiply" : "get_reduce_params",
        "sigmoid" : "get_reduce_params",
        "strided_slice" : "get_reduce_params",
        "concatenate" : "get_reduce_params",
        "tile" : "get_reduce_params",
        "expand_dims" : "get_reduce_params",
        "nn.conv2d" : "get_reduce_params",
        "nn.max_pool2d" : "get_reduce_params"
    }

    @staticmethod
    def get_reduce_params(op, attrs_keys):
        params = []
        for key in attrs_keys:
            if isinstance(op.attrs[key], tvm.ir.container.Array):
                params.append(list(op.attrs[key]))
            else:
                params.append(op.attrs[key])
        return params

    @staticmethod
    def get_params(op, opName):
        func_name = "GetRelayOpParams.{}".format(GetRelayOpParams.function_dict[opName])
        return eval(func_name)(op, GetRelayOpParams.param_keys[opName])

    @staticmethod
    def get_params_dict(op, opName):
        """Get params dict of "op" which name is "opName"
        The name of params set in "param_keys" list.

        Args:
            op (tvm.relay.expr.Call): op
            opName (str): name of op, such as "cast", "reshape"

        Returns:
            dict: dict of params
        """
        params_list = GetRelayOpParams.param_keys[opName]
        args_list = GetRelayOpParams.get_params(op, opName)
        args_dict = dict(map(lambda x,y:[x,y], params_list, args_list))
        return args_dict

class AttrChecker:
    @staticmethod
    def hasAttr(op, attr_name):
        """
            if attr_name = "op.name",  check hasAttr op.op.name
        """
        attrs = attr_name.split(".")
        attrs_past = [""]
        for i in attrs:
            eval("op" + ".".join(attrs_past))
            if hasattr(eval("op" + ".".join(attrs_past)), i):
                attrs_past.append(i)
            else:
                return False
        return True

def infer_shape(node):
    if node._checked_type_ is not None:
        shape = node.checked_type.shape
    else:
        shape = relay.frontend.common.infer_shape(node)
    return [int(i) for i in shape]

def get_accop_params(in_expr, out_expr, acc_func_name=None, para=None):
    in_checked_type = relay.frontend.common.infer_type(in_expr).checked_type
    out_checked_type = relay.frontend.common.infer_type(out_expr).checked_type
    params = [
        list(out_checked_type.shape),
        out_checked_type.dtype,
        in_checked_type.dtype,
        ]
    if acc_func_name is not None:
        params.append(acc_func_name)

    if para is not None:
        params += list(para)

    return params

def FoldConstant():
    """Fold the constant expressions in a Relay program.

    Returns
    -------
    ret : tvm.transform.Pass
        The registered pass for constant folding.
    """
    return _ffi_api.FoldConstant()

@function_pass(opt_level=1, required=["InferType"])
class YOLOVOpRemover:
    """
    remove unused op annotation.split_flg/dropout

    Parameters
    ----------


    Returns
    -------
    pass: FunctionPass
      The pass.
    """
    def __init__(self):
        pass

    @do_runing(lambda:True, False)
    def transform_function(self, func, mod, ctx):
        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)

        class RemoveUnusedOpMutator(tvm.relay.ExprMutator):
            def visit_call(self, call):
                import lyngor as lyn
                if call.op == tvm.relay.op.get("nn.softmax"):
                    # Expand softmax if axis == -1
                    i_shape = call.args[0].checked_type.shape
                    axis = call.attrs['axis']
                    axis =  axis if axis> 0 else len(i_shape) + axis
                    if axis == len(i_shape) - 1:
                        axes = [axis,]
                        x = call.args[0]
                        m = relay.op.max(x, axes, keepdims=True)
                        e = relay.op.exp(x - m)
                        out = e / relay.op.sum(e, axes, keepdims=True)
                        shape = relay.frontend.common.infer_shape(e)
                        if shape[1] == 8400:
                            import numpy as np
                            sum_weith = relay.const(np.ones(shape=(1, 1, 1, shape[3])).astype("float32"))
                            sum = relay.nn.conv2d(e, sum_weith, strides=[1, 1], padding=[0,0,0,0],
                            channels=1, kernel_size=[1, 1], data_layout="NHWC", kernel_layout="OHWI")
                            out = e / sum
                        return self.visit(out)

                new_fn = self.visit(call.op)
                new_args = [self.visit(arg) for arg in call.args]
                return tvm.relay.Call(new_fn, new_args, call.attrs)

        func = RemoveUnusedOpMutator().visit(func)
        return func

@function_pass(opt_level=1, required=["InferType"])
class RemoveUnusedOp:
    """
    remove unused op annotation.split_flg/dropout

    Parameters
    ----------


    Returns
    -------
    pass: FunctionPass
      The pass.
    """
    def __init__(self, ops=None):
        self.unused_op = ops#[tvm.relay.op.get("annotation.split_flg"),tvm.relay.op.get("dropout")]

    @do_runing(lambda:True, False)
    def transform_function(self, func, mod, ctx):
        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)
        remove_op = self
        class RemoveUnusedOpMutator(tvm.relay.ExprMutator):
            def visit_call(self, call):

                if call.op == tvm.relay.op.get("layout_transform"):
                    if call.attrs['src_layout'] == "NCHW" and call.attrs['dst_layout'] == "NHWC":
                        dilate = call.args[0]
                        if isinstance(dilate, tvm.relay.expr.Call) and dilate.op == tvm.relay.op.get("nn.dilate"):
                            # import pdb;pdb.set_trace()
                            strided = dilate.attrs['strides'][:]
                            if strided[0] == strided[1] == 1 and strided[2] == 1 and strided[3] == 1:
                                layout_transform = dilate.args[0]
                                if isinstance(layout_transform, tvm.relay.expr.Call) and layout_transform.op == tvm.relay.op.get("layout_transform"):
                                    if layout_transform.attrs['dst_layout'] == "NCHW" and layout_transform.attrs['src_layout'] == "NHWC":
                                        return self.visit(layout_transform.args[0])
                    if call.attrs['src_layout'] == call.attrs['dst_layout']:
                        return self.visit(call.args[0])
                    import lyngor as lyn
                    fit_map = {"lyn_pfit" : lyn.apu.pfit, "lyn_ffit" : lyn.apu.ffit, "lyn_sfit" : lyn.apu.sfit, "lyn_rfit" : lyn.apu.rfit}
                    if isinstance(call.args[0], tvm.relay.expr.Call):
                        if call.args[0].op.name in fit_map.keys():
                            fit = call.args[0]
                            if isinstance(fit.args[0], tvm.relay.expr.Call) and fit.args[0].op == tvm.relay.op.get("layout_transform"):
                                sslayout_transform = fit.args[0]
                                if sslayout_transform.attrs['src_layout'] == call.attrs['dst_layout'] and sslayout_transform.attrs['dst_layout'] == call.attrs['src_layout']:
                                    key = str(call.args[0].op.name)
                                    val = fit_map[key]
                                    return self.visit(val(sslayout_transform.args[0], **fit.attrs))

                    mulOp = call.args[0]
                    if isinstance(mulOp, tvm.relay.expr.Call) and mulOp.op == tvm.relay.op.get("multiply"):
                        fit = mulOp.args[1]
                        if isinstance(fit, tvm.relay.expr.Call) and fit.op.name in fit_map.keys():
                            if isinstance(fit.args[0], tvm.relay.expr.Call) and fit.args[0].op == tvm.relay.op.get("layout_transform"):
                                sslayout_transform = fit.args[0]
                                if sslayout_transform.attrs['src_layout'] == call.attrs['dst_layout'] and sslayout_transform.attrs['dst_layout'] == call.attrs['src_layout']:
                                    key = str(fit.op.name)
                                    val = fit_map[key]
                                    if isinstance(mulOp.args[0], relay.expr.Constant):
                                        const_scaler = mulOp.args[0].data.asnumpy()
                                        if all(const_scaler):
                                            sscaler = const_scaler[0]
                                            mulOut = relay.multiply(relay.expr.const(sscaler, const_scaler.dtype), val(sslayout_transform.args[0], **fit.attrs))
                                            return self.visit(mulOut)

                    if isinstance(call.args[0], tvm.relay.expr.Call) and call.args[0].op == tvm.relay.op.get("layout_transform"):
                        if call.attrs['dst_layout'] == call.args[0].attrs['src_layout']:
                            return self.visit(call.args[0].args[0])
                    if isinstance(call.args[0], tvm.relay.expr.Call) and call.args[0].op == tvm.relay.op.get("nn.upsampling") and call.args[0].attrs['layout'] == "NCHW":
                        if isinstance(call.args[0].args[0], tvm.relay.expr.Call) and call.args[0].args[0].op == tvm.relay.op.get("layout_transform"):
                            if call.attrs['dst_layout'] == call.args[0].args[0].attrs['src_layout'] == "NHWC":
                                if call.attrs['src_layout'] == call.args[0].args[0].attrs['dst_layout'] == "NCHW":
                                    # import pdb;pdb.set_trace()
                                    data = call.args[0].args[0].args[0]
                                    new_attrs = call.args[0].attrs
                                    out = relay.nn.upsampling(data, new_attrs['scale_h'], new_attrs['scale_w'], "NHWC", new_attrs['method'], new_attrs['align_corners'])
                                    return self.visit(out)
                    if isinstance(call.args[0], tvm.relay.expr.Call) and call.args[0].op == tvm.relay.op.get("add"):
                        if isinstance(call.args[0].args[0], tvm.relay.expr.Call) and call.args[0].args[0].op == tvm.relay.op.get("layout_transform"):
                            if isinstance(call.args[0].args[1], tvm.relay.expr.Call) and call.args[0].args[1].op == tvm.relay.op.get("layout_transform"):
                                if call.attrs['dst_layout'] == call.args[0].args[0].attrs['src_layout'] == call.args[0].args[1].attrs['src_layout']:
                                    if call.attrs['src_layout'] == call.args[0].args[0].attrs['dst_layout'] == call.args[0].args[1].attrs['dst_layout']:
                                        out = relay.add(call.args[0].args[0].args[0], call.args[0].args[1].args[0])
                                        return self.visit(out)

                    if isinstance(call.args[0], tvm.relay.expr.Call) and call.args[0].op == tvm.relay.op.get("nn.softmax") and call.args[0].attrs['axis'] == 1:
                        if isinstance(call.args[0].args[0], tvm.relay.expr.Call) and call.args[0].args[0].op == tvm.relay.op.get("layout_transform"):
                            if call.attrs['dst_layout'] == call.args[0].args[0].attrs['src_layout'] == "NHWC":
                                if call.attrs['src_layout'] == call.args[0].args[0].attrs['dst_layout'] == "NCHW":
                                    # import pdb;pdb.set_trace()
                                    data = call.args[0].args[0].args[0]
                                    new_attrs = call.args[0].attrs
                                    out = relay.nn.softmax(data, axis=3)
                                    return self.visit(out)
                if call.op == tvm.relay.op.get("cast"):
                    if call.args[0].checked_type.dtype == call.attrs["dtype"]:
                        return self.visit(call.args[0])
                    if isinstance(call.args[0], tvm.relay.expr.Call) and call.args[0].op == tvm.relay.op.get("cast"):
                        if call.attrs["dtype"] in ["int32", "float32"] and call.args[0].attrs["dtype"] == "int64":
                            return relay.cast(self.visit(call.args[0].args[0]), call.attrs["dtype"])
                    if call.attrs["dtype"] == "float32" and isinstance(call.args[0], tvm.relay.expr.Call) and call.args[0].op == tvm.relay.op.get("reshape"):
                        data = self.visit(call.args[0].args[0])
                        cast_out = relay.cast(data, call.attrs["dtype"])
                        reshape_out = relay.reshape(cast_out, call.args[0].attrs['newshape'])
                        return reshape_out
                if call.op == tvm.relay.op.get("expand_dims"):
                    axis = call.attrs["axis"]
                    num_newaxis = call.attrs['num_newaxis']
                    in_shape = []
                    in_shape = [i.value for i in call.args[0].checked_type.shape]
                    axis = len(in_shape) + axis + 1 if axis < 0 else axis
                    for i in range(num_newaxis):
                        in_shape.insert(axis, 1)
                    return relay.reshape(self.visit(call.args[0]), in_shape)
                if call.op == tvm.relay.op.get("reshape"):
                    if isinstance(call.args[0], tvm.relay.expr.Call) and call.args[0].op == tvm.relay.op.get("reshape"):
                        new_args = [self.visit(arg) for arg in call.args[0].args]
                        return relay.op.reshape(new_args[0], call.checked_type.shape)
                    shape0 = infer_shape(call.args[0])
                    shape1 = infer_shape(call)
                    if shape0 == shape1 and not isinstance(call.args[0], tvm.relay.expr.Var):
                        if (
                            AttrChecker.hasAttr(call.args[0], "op.name")
                            and call.args[0].op.name == "annotation.compiler_begin"
                        ):
                            return relay.op.reshape(call.args[0], call.checked_type.shape)
                        return self.visit(call.args[0])
                if call.op == tvm.relay.op.get("concatenate"):
                    if isinstance(call.args[0], tvm.relay.expr.Tuple) and  len(call.args[0]) == 1 and isinstance(call.args[0][0], tvm.relay.expr.Call):
                        return self.visit(call.args[0][0])

                if remove_op.unused_op is not None and call.op in remove_op.unused_op:
                    return self.visit(call.args[0])
                # pow(x, 2) => x * x; Fix the square of negative number is Nan.
                if call.op == tvm.relay.op.get("power"):
                    if isinstance(call.args[1], (tvm.relay.expr.Constant)):
                        data1 = call.args[1].data.asnumpy()
                        if data1.shape == () and int(data1) == 2:
                            data0 = self.visit(call.args[0])
                            return relay.op.multiply(data0, data0)
                        if data1.shape == () and data1 == 0.5:
                            data0 = self.visit(call.args[0])
                            return relay.op.sqrt(data0)
                if call.op == tvm.relay.op.get("nn.conv1d"):
                    if call.attrs['kernel_layout'] == "OIW" and call.attrs['data_layout'] == "NCW":
                        data = self.visit(call.args[0])
                        dim_N, dim_C, dim_W = call.args[0].checked_type.shape
                        weight = self.visit(call.args[1])
                        w_O, w_I, w_W = call.args[1].checked_type.shape
                        input_data = relay.op.reshape(data, [dim_N, dim_C, 1, dim_W])
                        input_weight = relay.op.reshape(weight, [w_O, w_I, 1, w_W])
                        strides = [1] + [i.value for i in call.attrs["strides"]]
                        padding = [0,0] + [i.value for i in call.attrs["padding"]]
                        dilation = [1] + [i.value for i in call.attrs["dilation"]]
                        kernel_size = [1] + [i.value for i in call.attrs["kernel_size"]]
                        out = relay.nn.conv2d(input_data, input_weight, strides=strides, padding=padding,
                                dilation=dilation, kernel_size=kernel_size, data_layout="NCHW",
                                kernel_layout="OIHW")
                        return relay.op.squeeze(out, axis=[2])
                if call.op == tvm.relay.op.get("add"):
                    if isinstance(call.args[0], tvm.relay.expr.Call) and call.args[0].op == tvm.relay.op.get("nn.conv1d"):
                        if call.args[0].attrs['kernel_layout'] == "OIW" and call.args[0].attrs['data_layout'] == "NCW":
                            data = self.visit(call.args[0].args[0])
                            dim_N, dim_C, dim_W = call.args[0].args[0].checked_type.shape
                            weight = self.visit(call.args[0].args[1])
                            w_O, w_I, w_W = call.args[0].args[1].checked_type.shape
                            add_data = self.visit(call.args[1])
                            input_data = relay.op.reshape(data, [dim_N, dim_C, 1, dim_W])
                            nhwc_data = relay.layout_transform(input_data, "NCHW", "NHWC")
                            input_weight = relay.op.reshape(weight, [w_O, w_I, 1, w_W])
                            strides = [1] + [i.value for i in call.args[0].attrs["strides"]]
                            padding = [0,0] + [i.value for i in call.args[0].attrs["padding"]]
                            dilation = [1] + [i.value for i in call.args[0].attrs["dilation"]]
                            kernel_size = [1] + [i.value for i in call.args[0].attrs["kernel_size"]]
                            # import pdb;pdb.set_trace()
                            out = relay.nn.conv2d(nhwc_data, input_weight, strides=strides, padding=padding,
                                    dilation=dilation, kernel_size=kernel_size, data_layout="NHWC",
                                    kernel_layout="OIHW")
                            add_data_reshape = relay.reshape(add_data, [-1])
                            out = out + add_data_reshape
                            out = relay.layout_transform(out, "NHWC", "NCHW")
                            return relay.op.squeeze(out, axis=[2])

                if call.op == tvm.relay.op.get("nn.conv2d_transpose"):
                    try:
                        conv2d_t_attrs =  call.attrs
                        data_layout = conv2d_t_attrs["data_layout"]
                        kernel_layout = conv2d_t_attrs["kernel_layout"]
                        kernel_size = conv2d_t_attrs['kernel_size']
                        strides = conv2d_t_attrs['strides']
                        output_padding = conv2d_t_attrs['output_padding']
                        if data_layout == "NCHW" and conv2d_t_attrs['groups'] == 1:
                            data = self.visit(call.args[0])
                            weight = self.visit(call.args[1])
                            if isinstance(conv2d_t_attrs['padding'], int):
                                pad_t = pad_l = pad_b = pad_r = conv2d_t_attrs['padding']
                            elif len(conv2d_t_attrs['padding']) == 4:
                                pad_t, pad_l, pad_b, pad_r = conv2d_t_attrs['padding']
                            elif len(conv2d_t_attrs['padding']) == 2:
                                pad_t = pad_b = conv2d_t_attrs['padding'][0]
                                pad_l = pad_r = conv2d_t_attrs['padding'][1]
                            else:
                                pad_t = pad_l = pad_b = pad_r = conv2d_t_attrs['padding'][0]
                            # """kernel 旋转180度"""
                            if kernel_layout == 'IHWO':
                                weight = relay.op.reshape(relay.op.reverse(relay.op.reshape(relay.op.transpose(weight, [3,0,1,2]), [0,0,-1]), axis=2), [0,0,kernel_size[0],kernel_size[1]])
                            elif kernel_layout == 'IOHW':
                                weight = relay.op.transpose(relay.op.reshape(relay.op.reverse(relay.op.reshape(weight, [0,0,-1]), axis=2), [0,0,kernel_size[0],kernel_size[1]]), [1,0,2,3])
                            else:
                                raise ValueError("not support now!")
                            lr = relay.op.nn.dilate(data, [1,1,strides[0],strides[1]])
                            padtop = kernel_size[0] - 1 - pad_t
                            padbottom = kernel_size[0] - 1 - pad_b + output_padding[0]
                            padleft = kernel_size[1] - 1 - pad_l
                            padright = kernel_size[1] - 1 - pad_r + output_padding[1]
                            conv_out = relay.op.nn.conv2d(lr, weight, padding=(padtop, padleft, padbottom, padright))
                            # print(lyngor.infer_shape(conv_out))
                            return conv_out
                    except:
                        pass

                if call.op == tvm.relay.op.get('nn.relu'):
                    res = call.args[0]
                    if isinstance(res, tvm.relay.expr.Call) and res.op == tvm.relay.op.get('reshape'):
                        add = res.args[0]
                        if isinstance(add, tvm.relay.expr.Call) and add.op == tvm.relay.op.get('add'):
                            add_const = add.args[1]
                            if isinstance(add_const, tvm.relay.expr.Constant):
                                const_shape = add_const.data.asnumpy().shape
                                add_input_shape = relay.frontend.common.infer_shape(add.args[0])
                                if (len(const_shape) == 1 and const_shape[-1] == add_input_shape[-1]) or \
                                    (len(const_shape) == 3 and len(add_input_shape) == 4 and const_shape[0] == add_input_shape[1] and const_shape[1] == const_shape[2] == 1):
                                    reshape = add.args[0]
                                    # import pdb;pdb.set_trace()
                                    if isinstance(reshape, tvm.relay.expr.Call) and reshape.op == tvm.relay.op.get('reshape'):
                                        in_shape = relay.frontend.common.infer_shape(reshape.args[0])
                                        out_shape = relay.frontend.common.infer_shape(call)
                                        if len(in_shape) - len(out_shape) == 2 and in_shape[-1] == out_shape[-1] and in_shape[0] == out_shape[0]:
                                            new_const = relay.reshape(add.args[1], [-1])
                                            new_add = relay.add(reshape.args[0], new_const)
                                            new_relu = relay.nn.relu(new_add)
                                            new_call = relay.reshape(new_relu, out_shape)
                                            return self.visit_call(new_call)

                if call.op == tvm.relay.op.get('add'):
                    add_const = call.args[1]
                    if isinstance(add_const, tvm.relay.expr.Constant):
                        const_shape = add_const.data.asnumpy().shape
                        add_input_shape = relay.frontend.common.infer_shape(call.args[0])
                        if (len(const_shape) == 1 and const_shape[-1] == add_input_shape[-1]) or \
                            (len(const_shape) == 3 and len(add_input_shape) == 4 and const_shape[0] == add_input_shape[1] and const_shape[1] == const_shape[2] == 1):
                            reshape = call.args[0]
                            # import pdb;pdb.set_trace()
                            if isinstance(reshape, tvm.relay.expr.Call) and reshape.op == tvm.relay.op.get('reshape'):
                                in_shape = relay.frontend.common.infer_shape(reshape.args[0])
                                out_shape = relay.frontend.common.infer_shape(call)
                                if len(in_shape) - len(out_shape) == 2 and in_shape[-1] == out_shape[-1] and in_shape[0] == out_shape[0]:
                                    new_const = relay.reshape(call.args[1], [-1])
                                    new_add = relay.add(reshape.args[0], new_const)
                                    new_call = relay.reshape(new_add, out_shape)
                                    return self.visit_call(new_call)

                new_fn = self.visit(call.op)
                new_args = [self.visit(arg) for arg in call.args]
                return tvm.relay.Call(new_fn, new_args, call.attrs)
            def visit_tuple_getitem(self, op):
                if isinstance(op.tuple_value, tvm.relay.Tuple) and len(op.tuple_value) == 1:
                    return self.visit(op.tuple_value[0])
                if isinstance(op.tuple_value, tvm.relay.Call) and op.tuple_value.op == tvm.relay.op.get("split") and op.tuple_value.attrs['indices_or_sections'] == 1:
                    return self.visit(op.tuple_value.args[0])
                tuple_value = self.visit(op.tuple_value)
                if not tuple_value.same_as(op.tuple_value):
                    return tvm.relay.TupleGetItem(tuple_value, op.index)
                return op

        func = RemoveUnusedOpMutator().visit(func)
        return func

@function_pass(opt_level=1, required=["InferType"])
class ReshapeMoveAndDel:
    def __init__(self):
        pass

    @do_runing(lambda:True)
    def transform_function(self, func, mod, ctx):
        class ReshapeMove(tvm.relay.ExprMutator):
            def __init__(self):
                super(ReshapeMove, self).__init__()
                self.LshMove = ['cast', 'tanh', 'lyn_mfit', 'lyn_cast2', 'lyn_recast', 'nn.relu']
                self.RshMove = ['lyn_Sswap']
                self.AllMove = ['multiply', 'add', 'subtract']
            def broad_check(self, call):
                args = call.args
                args_size = len(args)
                if args_size != 2:# Now Only support inputs num == 2
                    return call
                lsh = args[0]
                rsh = args[1]
                out_shape = infer_shape(call)
                if isinstance(lsh, tvm.relay.Call) and lsh.op == tvm.relay.op.get("reshape") \
                and isinstance(rsh, tvm.relay.Call) and rsh.op == tvm.relay.op.get("reshape"):
                    lsh_shape = infer_shape(lsh.args[0])
                    rsh_shape = infer_shape(rsh.args[0])
                    flag = True
                    if len(lsh_shape) == len(rsh_shape):
                        for i in range(len(lsh_shape)):
                            if lsh_shape[i] != rsh_shape[i] and lsh_shape[i] != 1 and rsh_shape[i] != 1:
                                flag = False
                        if flag:
                            new_call = tvm.relay.Call(call.op, [lsh.args[0], rsh.args[0]])
                            new_out_shape = infer_shape(new_call)
                            if np.prod(new_out_shape) != np.prod(out_shape):
                                return call
                            new_call = relay.reshape(new_call, out_shape)
                            return new_call

                    lsh_shape = infer_shape(lsh)
                    rsh_shape = infer_shape(rsh)
                    if len(lsh_shape) == len(rsh_shape) and len(lsh_shape) == 4:
                        if (lsh_shape[0] != 1 or rsh_shape[0] != 1) and (lsh_shape[0] * lsh_shape[1] == rsh_shape[0] * rsh_shape[1]):
                            new_lsh = relay.reshape(lsh, [1, lsh_shape[0] * lsh_shape[1], lsh_shape[2], lsh_shape[3]])
                            new_rsh = relay.reshape(rsh, [1, rsh_shape[0] * rsh_shape[1], rsh_shape[2], rsh_shape[3]])
                            new_call = tvm.relay.Call(call.op, [new_lsh, new_rsh])
                            new_call = relay.reshape(new_call, out_shape)
                            return new_call

                elif isinstance(lsh, tvm.relay.Call) and lsh.op == tvm.relay.op.get("reshape"):
                    lsh_shape = infer_shape(lsh.args[0])
                    rsh_shape = infer_shape(rsh)
                    if len(rsh_shape) == 1 and (rsh_shape[0] == lsh_shape[-1] or rsh_shape[0] == 1):
                        new_call = tvm.relay.Call(call.op, [lsh.args[0], rsh])
                        new_call = relay.reshape(new_call, out_shape)
                        return new_call

                elif isinstance(rsh, tvm.relay.Call) and rsh.op == tvm.relay.op.get("reshape"):
                    lsh_shape = infer_shape(lsh)
                    rsh_shape = infer_shape(rsh.args[0])
                    if len(lsh_shape) == 1 and len(rsh_shape) == 4:
                        if (rsh_shape[-1] == lsh_shape[0] or lsh_shape[0] == 1):
                            new_call = tvm.relay.Call(call.op, [lsh, rsh.args[0]])
                            new_call = relay.reshape(new_call, out_shape)
                            return new_call
                        elif out_shape[0] != 1:
                            new_rsh = relay.reshape(rsh.args[0], [1, out_shape[0] * out_shape[1], -1, out_shape[3]])
                            new_call = tvm.relay.Call(call.op, [lsh, new_rsh])
                            new_call = relay.reshape(new_call, out_shape)
                            return new_call

                # print(call)
                # import pdb;pdb.set_trace()
                return call

            def visit_call(self, call):
                new_fn = self.visit(call.op)
                new_args = [self.visit(arg) for arg in call.args]
                new_call = tvm.relay.Call(new_fn, new_args, call.attrs)

                args_size = len(new_args)
                if new_call.op == tvm.relay.op.get("reshape"):
                    reshape = new_call.args[0]
                    if isinstance(reshape, relay.expr.Call) and reshape.op == tvm.relay.op.get("reshape"):
                        input_shape = infer_shape(reshape.args[0])
                        out_shape = infer_shape(new_call)
                        new_reshape = relay.reshape(reshape.args[0], out_shape)
                        return new_reshape

                if new_call.op.name in self.LshMove and isinstance(new_args[0], tvm.relay.Call) and new_args[0].op == tvm.relay.op.get("reshape"):
                    if isinstance(new_args[0].args[0], tvm.relay.expr.Var):
                        return new_call
                    args = [new_args[0].args[0]]
                    new_shape = new_args[0].attrs['newshape']
                    for i in range(1, args_size):
                        args.append(new_args[i])
                    new_call = tvm.relay.Call(new_call.op, args, new_call.attrs)
                    new_reshape = relay.reshape(new_call, new_shape)
                    return new_reshape

                if new_call.op.name in self.RshMove and isinstance(new_args[1], tvm.relay.Call) and new_args[1].op == tvm.relay.op.get("reshape"):
                    args = []
                    pool = new_args[1].args[0]
                    if isinstance(pool, tvm.relay.Call) and pool.op == tvm.relay.op.get("nn.max_pool2d"):
                        return new_call
                    if isinstance(pool, tvm.relay.expr.Var):
                        return new_call
                    new_shape = new_args[1].attrs['newshape']
                    if len(new_shape) != 1:
                        return new_call
                    for i in range(args_size):
                        if i == 1:
                            args.append(new_args[i].args[0])
                        else:
                            args.append(new_args[i])
                    new_call = tvm.relay.Call(new_call.op, args, new_call.attrs)
                    new_reshape = relay.reshape(new_call, new_shape)
                    return new_reshape

                if new_call.op.name in self.AllMove:
                    in_shape = infer_shape(new_args[0])
                    if len(in_shape) == 1:
                        return new_call
                    new_shape = in_shape
                    for i in range(args_size):# check all args reshape or constant
                        if isinstance(new_args[i], tvm.relay.expr.Var):
                            return new_call
                        if isinstance(new_args[i], tvm.relay.Call) and new_args[i].op != tvm.relay.op.get("reshape"):
                            return new_call
                        in_shape2 = infer_shape(new_args[i])
                        if np.prod(in_shape) != np.prod(in_shape2):# broad_cast
                            return self.broad_check(new_call)
                        if isinstance(new_args[i], tvm.relay.Call) and new_args[i].op == tvm.relay.op.get("reshape"):
                            new_shape = infer_shape(new_args[i].args[0]) # mark reshape input shape as new shape

                    args = []
                    for i in range(args_size):# reshape all args shape as new_shape
                        new_reshape = relay.reshape(new_args[i], new_shape)
                        args.append(new_reshape)

                    new_call = tvm.relay.Call(new_call.op, args, new_call.attrs)
                    new_reshape = relay.reshape(new_call, in_shape)
                    return new_reshape

                if new_call.op.name == 'transpose' and isinstance(new_args[0], tvm.relay.Call) and new_args[0].op == tvm.relay.op.get("reshape"):
                    in_shape = infer_shape(new_args[0])
                    out_shape = infer_shape(new_call)
                    axes = new_call.attrs['axes']
                    dim1_cnt = 0
                    c_axes = axes
                    c_in_shape = in_shape
                    def check_ones(in_shape):
                        for i in range(len(in_shape)):
                            if in_shape[i] == 1:
                                return True
                        return False

                    while(check_ones(c_in_shape)):
                        flag = -1
                        new_shape = []
                        new_axes = []
                        for i in range(len(c_axes)):
                            if c_in_shape[c_axes[i].value] == 1:
                                flag = i
                                break

                        for i in range(len(c_in_shape)):
                            if i != c_axes[flag]:
                                new_shape.append(c_in_shape[i])
                            if c_axes[i] != c_axes[flag]:
                                if c_axes[i] > c_axes[flag]:
                                    new_axes.append(c_axes[i] - 1)
                                else:
                                    new_axes.append(c_axes[i])
                        c_in_shape = new_shape
                        c_axes = new_axes
                        dim1_cnt = dim1_cnt + 1

                    new_shape = []
                    new_axes = []
                    for i in range(dim1_cnt):
                        new_shape.append(1)
                        new_axes.append(i)
                    for i in range(len(c_in_shape)):
                        new_shape.append(c_in_shape[i])
                        new_axes.append(c_axes[i] + dim1_cnt)

                    new_call = relay.reshape(new_args[0], new_shape)
                    flag = True
                    for i in range(len(new_axes)):
                        if new_axes[i] == i:
                            continue
                        else:
                            flag = False
                            break
                    if flag == False:
                        new_call = relay.transpose(new_call, new_axes)
                    new_call = relay.reshape(new_call, out_shape)

                if new_call.op.name == 'nn.conv2d' and isinstance(new_args[0], tvm.relay.Call) and new_args[0].op == tvm.relay.op.get("reshape"):
                    input = new_args[0]
                    weight = new_args[1]
                    O, H, W, I = infer_shape(weight)
                    if H == 1:
                        N, xH, xW, C = infer_shape(input)
                        if N > 1 and xH == 1:
                            new_input = relay.reshape(input, (1, N, xW, C))
                        else:
                            new_input = new_args[0].args[0]
                        input_shape = infer_shape(new_input)
                        if len(input_shape) != 4 or input_shape[3] != I:
                            return new_call
                        out_shape = infer_shape(new_call)
                        if out_shape[0] == 1 and input_shape[0] != 1:
                            return new_call
                        new_conv = relay.nn.conv2d(new_input, weight, strides=call.attrs['strides'], padding=call.attrs['padding'],
                        dilation=call.attrs['dilation'], groups=call.attrs['groups'], kernel_size=[H, W],
                        data_layout=call.attrs['data_layout'], kernel_layout=call.attrs['kernel_layout'],
                        out_layout=call.attrs['out_layout'], out_dtype=call.attrs['out_dtype'],
                        is_depthwise=call.attrs['is_depthwise'])
                        new_call = relay.reshape(new_conv, out_shape)
                        return new_call

                if new_call.op.name == 'nn.batch_matmul':
                    lsh = new_args[0]
                    rsh = new_args[1]
                    out_shape = infer_shape(new_call)
                    if isinstance(lsh, tvm.relay.Call) and lsh.op == tvm.relay.op.get("reshape") and \
                    isinstance(rsh, tvm.relay.Call) and rsh.op == tvm.relay.op.get("reshape"):
                        l_inshape = infer_shape(lsh.args[0])
                        l_outshape = infer_shape(lsh)
                        r_inshape = infer_shape(rsh.args[0])
                        r_outshape = infer_shape(rsh)
                        if len(l_inshape) == len(r_inshape) and len(l_inshape) == 4 and l_inshape[-2:] == l_outshape[-2:]\
                        and len(l_outshape) == len(r_outshape) and len(l_outshape) == 4 and r_inshape[-2:] == r_outshape[-2:]:
                            new_call = tvm.relay.Call(new_call.op, [lsh.args[0], rsh.args[0]], new_call.attrs)
                            new_call = relay.reshape(new_call, out_shape)
                            return new_call

                if new_call.op.name == 'concatenate':
                    tuple = new_call.args[0]

                    in_shapes = []
                    out_shapes = []
                    new_tuple = []
                    call_out_shape = infer_shape(new_call)
                    axis = (new_call.attrs['axis'] + len(call_out_shape)) % len(call_out_shape)
                    for i in range(len(tuple)):
                        if isinstance(tuple[i], tvm.relay.Call) and tuple[i].op == tvm.relay.op.get("reshape"):
                            in_shape = infer_shape(tuple[i].args[0])
                            out_shape = infer_shape(tuple[i])
                            if len(in_shape) != len(out_shape):
                                return new_call
                            in_shapes.append(in_shape)
                            out_shapes.append(out_shape)
                        else:
                            return new_call

                        if i != 0:
                            in1_shape = infer_shape(tuple[i-1].args[0])
                            in0_shape = infer_shape(tuple[i].args[0])
                            if in0_shape[:axis] != in1_shape[:axis] or in0_shape[axis+1:] != in1_shape[axis+1:]:
                                return new_call

                        new_tuple.append(tuple[i].args[0])

                    for i in range(len(in_shapes)):
                        for j in range(len(in_shapes[i]) - 1, axis - 1, -1):
                            if in_shapes[i][j] != out_shapes[i][j]:
                                return new_call

                    new_call = relay.concatenate(new_tuple, axis)
                    new_call = relay.reshape(new_call, call_out_shape)
                    return new_call

                if new_call.op.name == 'take' and isinstance(new_args[0], tvm.relay.Call) and new_args[0].op == tvm.relay.op.get("reshape"):
                    arg_in_shape = infer_shape(new_args[0].args[0])
                    arg_out_shape = infer_shape(new_args[0])
                    out_shape = infer_shape(new_call)
                    if len(arg_in_shape) > len(arg_out_shape) and arg_in_shape[len(arg_in_shape) - len(arg_out_shape):] == arg_out_shape:
                        new_input = new_args[0].args[0]
                        axis = (new_call.attrs.axis + len(out_shape)) % len(out_shape)
                        new_take = relay.take(new_input, indices=new_args[1], axis=axis + len(arg_in_shape) - len(arg_out_shape), ids=new_call.attrs.indices,)
                        new_call = relay.reshape(new_take, out_shape)
                        return new_call

                if new_call.op.name == 'squeeze':
                    out_shape = infer_shape(new_call)
                    in_shape = infer_shape(new_call.args[0])
                    if len(in_shape) <= 4:
                        new_call = relay.reshape(new_call.args[0], out_shape)
                        return new_call

                return new_call

        class ReshapeDel(tvm.relay.ExprMutator):
            def visit_call(self, call):
                if call.op == tvm.relay.op.get("reshape"):
                    reshape = call.args[0]
                    if isinstance(reshape, relay.expr.Call) and reshape.op == tvm.relay.op.get("reshape"):
                        input_shape = infer_shape(reshape.args[0])
                        out_shape = infer_shape(call)
                        new_reshape = relay.reshape(reshape.args[0], out_shape)
                        return self.visit(new_reshape)

                    input_shape = infer_shape(reshape)
                    out_shape = infer_shape(call)
                    if input_shape == out_shape:
                        return self.visit(reshape)

                    trans = call.args[0]
                    if isinstance(trans, relay.expr.Call) and trans.op == tvm.relay.op.get("transpose"):
                        reshape2 = trans.args[0]
                        if isinstance(reshape2, relay.expr.Call) and reshape2.op == tvm.relay.op.get("reshape"):
                            in_shape1 = infer_shape(reshape2)
                            in_shape2 = infer_shape(trans)
                            out_shape = infer_shape(call)
                            axes = trans.attrs['axes']
                            if len(in_shape2) == 4 and len(out_shape) == 3 and in_shape2[1:] == out_shape and axes[0] == 0 and in_shape2[0] == 1:
                                new_shape = reshape2.attrs['newshape']
                                new_reshape = relay.reshape(reshape2.args[0], new_shape[1:])
                                new_axis = []
                                for i in range(1, 4):
                                    new_axis.append(axes[i] - 1)
                                new_trans = relay.transpose(new_reshape, new_axis)
                                return self.visit(new_trans)

                    input_shape = infer_shape(call.args[0])
                    out_shape = infer_shape(call)
                    if input_shape == out_shape:
                        return self.visit(call.args[0])

                new_fn = self.visit(call.op)
                new_args = [self.visit(arg) for arg in call.args]
                return tvm.relay.Call(new_fn, new_args, call.attrs)

        class TransMove(tvm.relay.ExprMutator):
            def __init__(self):
                super(TransMove, self).__init__()
                self.LshMove = ['sigmoid']
                self.RshMove = []
                self.AllMove = ['add', 'concatenate', 'subtract', 'multiply']

            def make_reaxes(self, axes):
                new_axes = []
                for i in range(len(axes)):
                    for j in range(len(axes)):
                        if axes[j].value == i:
                            new_axes.append(j)
                            break
                return new_axes

            def visit_call(self, call):
                new_fn = self.visit(call.op)
                new_args = [self.visit(arg) for arg in call.args]
                new_call = tvm.relay.Call(new_fn, new_args, call.attrs)

                if new_call.op.name == 'layout_transform':
                    src_layout = new_call.attrs['src_layout']
                    dst_layout = new_call.attrs['dst_layout']
                    if src_layout == 'NHWC' and dst_layout == 'NCHW':
                        new_call = relay.transpose(new_call.args[0], [0, 3, 1, 2])
                    if src_layout == 'NCHW' and dst_layout == 'NHWC':
                        new_call = relay.transpose(new_call.args[0], [0, 2, 3, 1])
                    return new_call

                if new_call.op.name in self.LshMove:
                    trans = new_call.args[0]
                    if isinstance(trans, relay.expr.Call) and trans.op == tvm.relay.op.get("transpose"):
                        axes = trans.attrs['axes']
                        new_call = tvm.relay.Call(new_call.op, [trans.args[0]], new_call.attrs)
                        new_trans = relay.transpose(new_call, axes)
                        return new_trans

                if new_call.op.name in self.AllMove:
                    if new_call.op.name == 'concatenate':
                        inputs = new_call.args[0]
                    else:
                        inputs = new_call.args
                    l_input = inputs[0]
                    r_input = inputs[1]
                    if isinstance(l_input, relay.expr.Call) and l_input.op == tvm.relay.op.get("transpose"):
                        # if new_call.op.name != 'add' and new_call.op.name != 'concatenate':
                        #     import pdb;pdb.set_trace()
                        l_axes = l_input.attrs['axes']
                        new_inputs = [l_input.args[0]]
                        input_shape = infer_shape(l_input)
                        for i in range(1, len(inputs)):
                            if isinstance(inputs[i], relay.expr.Call) and inputs[i].op == tvm.relay.op.get("transpose"):
                                input_axes = inputs[i].attrs['axes']
                                if l_axes == input_axes:
                                    new_inputs.append(inputs[i].args[0])
                                    continue
                            elif isinstance(inputs[i], relay.expr.Constant):
                                i_input = inputs[i]
                                i_shape = infer_shape(i_input)
                                if len(i_shape) == 1 and i_shape[-1] == input_shape[-1]:
                                    i_input = relay.expand_dims(i_input, axis=0, num_newaxis= len(input_shape) - len(i_shape))
                                    i_shape = infer_shape(i_input)
                                    new_axes = self.make_reaxes(l_axes)
                                    new_input_i = relay.transpose(i_input, new_axes)
                                    new_inputs.append(new_input_i)
                                    continue

                                if i_shape == input_shape:
                                    new_axes = self.make_reaxes(l_axes)
                                    new_input_i = relay.transpose(i_input, new_axes)
                                    new_inputs.append(new_input_i)
                                    continue

                            return new_call

                        if new_call.op.name == 'concatenate':
                            axis = (new_call.attrs['axis'] + len(l_axes)) % len(l_axes)
                            new_axis = l_axes[axis]
                            new_call = relay.concatenate(new_inputs, new_axis.value)
                        else:
                            new_call = tvm.relay.Call(new_call.op, new_inputs, new_call.attrs)
                        new_trans = relay.transpose(new_call, l_axes)
                        return new_trans

                    if isinstance(l_input, relay.expr.Constant) and isinstance(r_input, relay.expr.Call) and r_input.op == tvm.relay.op.get("transpose") and new_call.op.name != 'concatenate':
                        # if new_call.op.name != 'add' and new_call.op.name != 'concatenate':
                        #     import pdb;pdb.set_trace()
                        r_axes = r_input.attrs['axes']
                        new_inputs = []
                        input_shape = infer_shape(r_input)
                        for i in range(0, len(inputs)):
                            if isinstance(inputs[i], relay.expr.Call) and inputs[i].op == tvm.relay.op.get("transpose"):
                                input_axes = inputs[i].attrs['axes']
                                if r_axes == input_axes:
                                    new_inputs.append(inputs[i].args[0])
                                    continue
                            elif isinstance(inputs[i], relay.expr.Constant):
                                i_input = inputs[i]
                                i_shape = infer_shape(i_input)
                                if i_shape == 1 and i_shape == input_shape[-1]:
                                    i_input = relay.expand_dims(i_input, axis=0, num_newaxis= len(input_shape) - len(i_shape))
                                    i_shape = infer_shape(i_input)
                                    new_axes = self.make_reaxes(r_axes)
                                    new_input_i = relay.transpose(i_input, new_axes)
                                    new_inputs.append(new_input_i)
                                    continue

                                if i_shape == input_shape:
                                    new_axes = self.make_reaxes(r_axes)
                                    new_input_i = relay.transpose(i_input, new_axes)
                                    new_inputs.append(new_input_i)
                                    continue

                            return new_call
                        new_call = tvm.relay.Call(new_call.op, new_inputs, new_call.attrs)
                        new_trans = relay.transpose(new_call, r_axes)
                        return new_trans

                if new_call.op.name == 'reshape':
                    trans = new_call.args[0]
                    if isinstance(trans, relay.expr.Call) and trans.op == tvm.relay.op.get("transpose"):
                        trans_shape = infer_shape(trans)
                        new_shape = infer_shape(new_call)
                        axes = trans.attrs['axes']

                        if len(axes) == 4 and len(new_shape) == 3 and axes[0] == 0 and axes[1] == 3 and axes[2] == 1 and axes[3] == 2 \
                        and trans_shape[0] == new_shape[0] and trans_shape[1] == new_shape[1] and new_shape[2] == trans_shape[2] * trans_shape[3]:
                            """
                            input (N, C, H, W)            input (N, C, H, W)
                            |                             |
                            trans               =>        reshape(N, C, H*W)
                            |                             |
                            reshape(N, H*W, C)            trans
                            """
                            new_reshape = relay.reshape(trans.args[0], [new_shape[0], new_shape[2], new_shape[1]])
                            new_trans = relay.transpose(new_reshape, [0, 2, 1])
                            return new_trans

                        if len(axes) == 3 and len(new_shape) == 3 and trans_shape[-1] == new_shape[-1] and trans_shape[0] == 1 \
                        and axes[0] == 0 and np.prod(new_shape[:2]) == trans_shape[1]:
                            """
                            input (1, C, H*W)            input (1, C, H*W)
                            |                             |
                            trans (1, H*W, C)  =>        reshape(C, H, W)
                            |                             |
                            reshape(H, W, C)              trans(H, W, C)
                            """
                            new_reshape = relay.reshape(trans.args[0], (new_shape[-1], new_shape[0], new_shape[1]))
                            new_trans = relay.transpose(new_reshape, [1, 2, 0])
                            return new_trans

                        if len(axes) == 3 and len(new_shape) == 4 and trans_shape[-1] == new_shape[-1] and trans_shape[0] == 1 \
                        and axes[0] == 0 and new_shape[0] == 1 and np.prod(new_shape[1:3]) == trans_shape[1]:
                            """
                            input (1, C, H*W)          input (1, C, H*W)
                            |                             |
                            trans (1, H*W, C)  =>      reshape(1, C, H, W)
                            |                             |
                            reshape(1, H, W, C)         trans(1, H, W, C)
                            """
                            new_reshape = relay.reshape(trans.args[0], (new_shape[0], new_shape[-1], new_shape[1], new_shape[2]))
                            new_trans = relay.transpose(new_reshape, [0, 2, 3, 1])
                            return new_trans

                        if len(axes) == 3 and len(new_shape) == 3 and trans_shape[-1] == new_shape[-1] and new_shape[0] == 1 \
                        and np.prod(trans_shape[:2]) == new_shape[1] and axes[0] == 1 and axes[1] == 2:
                            """
                            input (C, H, W)          input (C, H, W)
                            |                             |
                            trans (H, W, C)  =>      reshape(1, C, H*W)
                            |                             |
                            reshape(1, H*W, C)         trans(1, H*W, C)
                            """
                            new_reshape = relay.reshape(trans.args[0], (new_shape[0], new_shape[-1], new_shape[1]))
                            new_trans = relay.transpose(new_reshape, [0, 2, 1])
                            return new_trans

                        if len(axes) == 3 and len(new_shape) == 3 and trans_shape[-1] == new_shape[-1] and trans_shape[0] == 1 \
                        and trans_shape[0] == new_shape[1] and trans_shape[1] == new_shape[0]:
                            """
                            input (X, 1, Y)          input (X, 1, Y)
                            |                             |
                            trans (1, Y, X)  =>      trans(Y, 1, X)
                            |
                            reshape(Y, 1, X)
                            """
                            axes1 = [1, 0, 2]
                            axes2 = trans.attrs['axes']
                            new_axes = []
                            if len(axes1) == len(axes2):
                                for i in range(len(axes2)):
                                    new_axes.append(axes2[axes1[i]])

                            new_call = relay.transpose(trans.args[0], new_axes)
                            return new_call

                        conv = trans.args[0]
                        if isinstance(conv, relay.expr.Call) and conv.op == tvm.relay.op.get("nn.conv2d"):
                            trans2 = conv.args[0]
                            if isinstance(trans2, relay.expr.Call) and trans2.op == tvm.relay.op.get("transpose"):
                                in_shape = infer_shape(trans)
                                out_shape = infer_shape(new_call)
                                weight_shape = infer_shape(conv.args[1])
                                axes1 = trans.attrs['axes']
                                axes2 = trans2.attrs['axes']

                                if len(out_shape) == 3 and len(in_shape) == 4 and in_shape[1:] == out_shape and weight_shape == [1, 1, 1, 16] \
                                and axes1[0] == 0 and axes1[1] == 3 and axes1[2] == 1 and axes2[0] == 0 and axes2[1] == 2 and axes2[2] == 1:
                                # yolov8 only
                                    input = trans2.args[0]
                                    new_conv = relay.nn.conv2d(input, conv.args[1], strides=conv.attrs['strides'], padding=conv.attrs['padding'],
                                    dilation=conv.attrs['dilation'], groups=conv.attrs['groups'], kernel_size=conv.attrs['kernel_size'],
                                    data_layout=conv.attrs['data_layout'], kernel_layout=conv.attrs['kernel_layout'],
                                    out_layout=conv.attrs['out_layout'], out_dtype=conv.attrs['out_dtype'],
                                    is_depthwise=conv.attrs['is_depthwise'])
                                    new_shape = infer_shape(new_conv)
                                    new_reshape = relay.reshape(new_conv, (-1, new_shape[1], new_shape[2]))
                                    new_trans = relay.transpose(new_reshape, [0, 2, 1])
                                    return new_trans

                if new_call.op.name == 'max' and new_call.attrs['keepdims']:
                    trans = new_call.args[0]
                    if isinstance(trans, relay.expr.Call) and trans.op == tvm.relay.op.get("transpose"):
                        axes = trans.attrs['axes']
                        axis = new_call.attrs['axis']
                        new_axis = []
                        for i in range(len(axis)):
                            axis_i = (axis[i] + len(axes)) % len(axes)
                            new_axis.append(axes[axis_i.value].value)

                        new_max = relay.max(trans.args[0], axis=new_axis, keepdims=new_call.attrs['keepdims'], exclude=new_call.attrs['exclude'])
                        new_trans = relay.transpose(new_max, axes)
                        return new_trans

                if new_call.op.name == 'strided_slice':
                    trans = new_call.args[0]
                    if isinstance(trans, relay.expr.Call) and trans.op == tvm.relay.op.get("transpose"):
                        axes = trans.attrs['axes']
                        begin = new_call.attrs['begin']
                        end = new_call.attrs['end']
                        strides = new_call.attrs['strides']
                        new_begin = [0] * len(axes)
                        new_end = [0] * len(axes)
                        new_strides = [0] * len(axes)
                        for i in range(len(axes)):
                            new_begin[axes[i].value] = begin[i].value
                            new_end[axes[i].value] = end[i].value
                            new_strides[axes[i].value] = strides[i].value
                        new_slice = relay.strided_slice(trans.args[0], begin=new_begin, end=new_end, strides=new_strides)
                        new_trans = relay.transpose(new_slice, axes)
                        return new_trans

                if new_call.op.name == 'lyn_broad_mac':
                    trans = new_call.args[0]
                    if isinstance(trans, relay.expr.Call) and trans.op == tvm.relay.op.get("transpose"):
                        mul_const = new_call.args[1]
                        add_const = new_call.args[2]
                        input = trans.args[0]
                        axes = trans.attrs['axes']
                        mul_shape = infer_shape(mul_const)
                        add_shape = infer_shape(add_const)
                        if len(axes) > len(mul_shape):
                            mul_const = relay.expand_dims(mul_const, axis=0, num_newaxis= len(axes) - len(mul_shape))
                            add_const = relay.expand_dims(add_const, axis=0, num_newaxis= len(axes) - len(add_shape))
                            mul_shape = infer_shape(mul_const)
                            add_shape = infer_shape(add_const)

                        if len(axes) == len(mul_shape):
                            new_axes = []
                            for i in range(len(axes)):
                                for j in range(len(axes)):
                                    if axes[j].value == i:
                                        new_axes.append(j)
                                        break
                            mul_const = relay.transpose(mul_const, new_axes)
                            add_const = relay.transpose(add_const, new_axes)
                            new_mul = relay.multiply(input, mul_const)
                            new_add = relay.add(new_mul, add_const)
                            new_trans = relay.transpose(new_add, axes)
                            return new_trans

                if new_call.op.name == 'broadcast_to':
                    trans = new_call.args[0]
                    if isinstance(trans, relay.expr.Call) and trans.op == tvm.relay.op.get("transpose"):
                        in_shape = infer_shape(trans)
                        out_shape = infer_shape(new_call)
                        if in_shape == out_shape:
                            return trans

                return new_call

            def visit_tuple_getitem(self, op):
                tuple_value = self.visit(op.tuple_value)
                if isinstance(tuple_value, tvm.relay.expr.Tuple):
                    return tuple_value[op.index]
                if isinstance(tuple_value, tvm.relay.expr.Call) and tuple_value.op == tvm.relay.op.get("split"):
                    trans = tuple_value.args[0]
                    if isinstance(trans, tvm.relay.expr.Call) and trans.op == tvm.relay.op.get("transpose"):
                        axes = trans.attrs['axes']
                        axis = tuple_value.attrs['axis']
                        new_axis = axes[axis]
                        if isinstance(tuple_value.attrs['indices_or_sections'], tvm.tir.expr.IntImm):
                            new_split = relay.split(trans.args[0], indices_or_sections=tuple_value.attrs['indices_or_sections'].value, axis=new_axis.value)
                        else:
                            new_split = relay.split(trans.args[0], indices_or_sections=tuple_value.attrs['indices_or_sections'], axis=new_axis.value)
                        new_op = relay.transpose(new_split[op.index], axes)
                        return new_op
                new_op = relay.expr.TupleGetItem(tuple_value, op.index)
                return new_op

        class TransDel(tvm.relay.ExprMutator):
            def visit_call(self, call):

                if call.op == tvm.relay.op.get("transpose"):
                    trans = call.args[0]
                    if isinstance(trans, relay.expr.Call) and trans.op == tvm.relay.op.get("transpose"):
                        axes1 = call.attrs['axes']
                        axes2 = trans.attrs['axes']
                        new_axes = []
                        if len(axes1) == len(axes2):
                            for i in range(len(axes2)):
                                new_axes.append(axes2[axes1[i].value])

                        new_call = relay.transpose(trans.args[0], new_axes)
                        return self.visit(new_call)

                    axes = call.attrs['axes']
                    del_trans = True
                    for i in range(len(axes)):
                        if i != axes[i]:
                            del_trans = False
                            break
                    if del_trans:
                        return self.visit(call.args[0])

                new_fn = self.visit(call.op)
                new_args = [self.visit(arg) for arg in call.args]
                return tvm.relay.Call(new_fn, new_args, call.attrs)

        class CastDel(tvm.relay.ExprMutator):
            def visit_call(self, call):
                new_fn = self.visit(call.op)
                new_args = [self.visit(arg) for arg in call.args]
                new_call = tvm.relay.Call(new_fn, new_args, call.attrs)
                if isinstance(new_call, tvm.relay.expr.Call) and new_call.op == tvm.relay.op.get("cast"):
                    cast2 = new_call.args[0]
                    out_dtype = new_call.attrs['dtype']
                    if isinstance(cast2, tvm.relay.expr.Call) and cast2.op == tvm.relay.op.get("cast"):
                        recast = cast2.args[0]
                        if isinstance(recast, tvm.relay.expr.Call) and recast.op == tvm.relay.op.get("lyn_recast"):
                            in_dtype = recast.attrs['dtype']
                            if (out_dtype == 'int32' and in_dtype == 'int16') or (out_dtype == in_dtype):
                                return recast
                            else:
                                new_cast = relay.cast(recast, out_dtype)
                                return new_cast
                return new_call

        func = ReshapeMove().visit(func)
        #TODO: 当前reshape推导时间过慢，原因为输入推导输出时输入需进行多次形状推导导致，后续需要重构ReshapeMove，使用cc重构pass或输出推导输入
        func = ReshapeDel().visit(func)
        func = TransMove().visit(func)
        func = TransDel().visit(func)
        func = CastDel().visit(func)
        return func

@function_pass(opt_level=1, required=["InferType"])
class SpeechTrans:
    def __init__(self):
        pass

    @do_runing(lambda:True)
    def transform_function(self, func, mod, ctx):
        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)

        class SpeechTrans(tvm.relay.ExprMutator):
            def visit_call(self, call):
                import lyngor as lyn
                if call.op.name == "transpose":
                    axes = call.attrs['axes']
                    reshape1 = call.args[0]
                    if len(axes) == 3 and isinstance(reshape1, tvm.relay.Call) and reshape1.op == tvm.relay.op.get("reshape"):
                        add = reshape1.args[0]
                        if isinstance(add, tvm.relay.Call) and add.op == tvm.relay.op.get("add"):
                            conv = add.args[0]
                            add_const = add.args[1]
                            if isinstance(conv, tvm.relay.Call) and conv.op == tvm.relay.op.get("nn.conv2d"):
                                reshape2 = conv.args[0]
                                weight = conv.args[1]
                                if isinstance(reshape2, tvm.relay.Call) and reshape2.op == tvm.relay.op.get("reshape"):
                                    trans = reshape2.args[0]
                                    outshape = infer_shape(reshape2)
                                    in_shape = infer_shape(trans)
                                    if in_shape == outshape[1:] and isinstance(trans, tvm.relay.Call) and trans.op == tvm.relay.op.get("transpose"):
                                        axes2 = trans.attrs['axes']
                                        if len(axes2) == 3 and axes2 == axes and axes[0] == 1 and axes[1] == 0:
                                            new_input = trans.args[0]
                                            new_reshape = relay.reshape(new_input, (1, in_shape[1], in_shape[0], in_shape[2]))
                                            new_conv = relay.nn.conv2d(new_reshape, weight, strides=conv.attrs['strides'], padding=conv.attrs['padding'],
                                            dilation=conv.attrs['dilation'], groups=conv.attrs['groups'], kernel_size=conv.attrs['kernel_size'],
                                            data_layout=conv.attrs['data_layout'], kernel_layout=conv.attrs['kernel_layout'],
                                            out_layout=conv.attrs['out_layout'], out_dtype=conv.attrs['out_dtype'],
                                            is_depthwise=conv.attrs['is_depthwise'])
                                            new_add = relay.add(new_conv, add_const)
                                            now_shape = infer_shape(new_add)
                                            new_shape = reshape1.attrs.newshape
                                            new_reshape = relay.reshape(new_add, (-1, new_shape[0], now_shape[-1] // new_shape[-1], new_shape[-1]))
                                            new_trans = relay.transpose(new_reshape, [0, 2, 1, 3])
                                            out_shape = infer_shape(call)
                                            new_reshape = relay.reshape(new_trans, out_shape)
                                            return self.visit(new_reshape)

                new_fn = self.visit(call.op)
                new_args = [self.visit(arg) for arg in call.args]
                return tvm.relay.Call(new_fn, new_args, call.attrs)

        class BroadComput(tvm.relay.ExprMutator):
            def visit_call(self, call):

                def Broad(call, to):
                    weight = np.ones(to, 'float32').reshape(to, 1, 1, 1)
                    weight = relay.const(weight)
                    new_call = relay.nn.conv2d(call, weight, data_layout='NHWC', kernel_layout='OHWI')
                    return new_call

                if call.op.name == 'subtract':
                    lsh = call.args[0]
                    rsh = call.args[1]
                    l_shape = infer_shape(lsh)
                    r_shape = infer_shape(rsh)
                    out_shape = infer_shape(call)
                    if len(out_shape) == 4 and isinstance(lsh, tvm.relay.Call) and isinstance(rsh, tvm.relay.Call) and l_shape != r_shape:
                        if l_shape[-1] == 1 and r_shape[-1] != 1:
                            if len(l_shape) == 3:
                                lsh = relay.reshape(lsh, (1, l_shape[0], l_shape[1], l_shape[2]))
                            lsh = Broad(lsh, r_shape[-1])
                            if len(l_shape) == 3:
                                lsh = relay.reshape(lsh, (l_shape[0], l_shape[1], r_shape[-1]))
                            new_call = tvm.relay.Call(call.op, [lsh, rsh])
                            return self.visit(new_call)

                        elif l_shape[-1] != 1 and r_shape[-1] == 1:
                            if len(r_shape) == 3:
                                rsh = relay.reshape(rsh, (1, r_shape[0], r_shape[1], r_shape[2]))
                            rsh = Broad(rsh, l_shape[-1])
                            if len(r_shape) == 3:
                                rsh = relay.reshape(rsh, (r_shape[0], r_shape[1], l_shape[-1]))
                            new_call = tvm.relay.Call(call.op, [lsh, rsh])
                            return self.visit(new_call)

                        elif l_shape[-2] == 1 and r_shape[-2] != 1:
                            if len(l_shape) == 3:
                                lsh = relay.reshape(lsh, (1, l_shape[0], l_shape[1], l_shape[2]))
                            lsh = relay.reshape(lsh, (1, l_shape[0], l_shape[2], l_shape[1]))
                            lsh = Broad(lsh, r_shape[-2])
                            lsh = relay.transpose(lsh, [0, 1, 3, 2])
                            if len(l_shape) == 3:
                                lsh = relay.reshape(lsh, (l_shape[0], r_shape[-2], l_shape[-1]))
                            new_call = tvm.relay.Call(call.op, [lsh, rsh])
                            return self.visit(new_call)

                        elif l_shape[-2] != 1 and r_shape[-2] == 1:
                            if len(r_shape) == 3:
                                rsh = relay.reshape(rsh, (1, r_shape[0], r_shape[1], r_shape[2]))
                            rsh = relay.reshape(rsh, (1, r_shape[0], r_shape[2], r_shape[1]))
                            rsh = Broad(rsh, l_shape[-2])
                            rsh = relay.transpose(rsh, [0, 1, 3, 2])
                            rsh = relay.reshape(rsh, (r_shape[0], l_shape[-2], r_shape[-1]))
                            new_call = tvm.relay.Call(call.op, [lsh, rsh])
                            return self.visit(new_call)

                new_fn = self.visit(call.op)
                new_args = [self.visit(arg) for arg in call.args]
                return tvm.relay.Call(new_fn, new_args, call.attrs)

        class DelTrans(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(DelTrans, self).__init__()
                self.input = wildcard()
                self.weight = is_constant()
                self.trans0 = is_op('transpose')(self.input)
                self.reshape0 = is_op('reshape')(self.trans0)
                self.pattern = is_op('nn.conv2d')(self.reshape0, self.weight)

            def callback(self, pre, post, node_map):
                # import pdb;pdb.set_trace()
                input = node_map[self.input][0]
                weight = node_map[self.weight][0]
                trans0 = node_map[self.trans0][0]
                reshape0 = node_map[self.reshape0][0]
                conv = node_map[self.pattern][0]
                axes = trans0.attrs['axes']
                in_shape = infer_shape(trans0)
                out_shape = infer_shape(reshape0)
                if in_shape[2]*in_shape[3] == out_shape[-1] and out_shape[0] == 1 and out_shape[1] == in_shape[0] and len(axes) == 4 and axes[1] == 2 and axes[2] == 1 and axes[3] == 3:
                    input_shape = infer_shape(input)
                    weight_shape = infer_shape(weight)
                    new_weight = relay.reshape(weight, (weight_shape[0], -1, weight_shape[2], input_shape[3]))
                    new_conv = relay.nn.conv2d(input, new_weight,strides=conv.attrs['strides'], padding=conv.attrs['padding'],
                    dilation=conv.attrs['dilation'], groups=conv.attrs['groups'], kernel_size=[weight_shape[3] // input_shape[3], weight_shape[2]],
                    data_layout=conv.attrs['data_layout'], kernel_layout=conv.attrs['kernel_layout'],
                    out_layout=conv.attrs['out_layout'], out_dtype=conv.attrs['out_dtype'],
                    is_depthwise=conv.attrs['is_depthwise'])
                    out_shape = infer_shape(conv)
                    new_conv = relay.reshape(new_conv, out_shape)
                    return new_conv
                return post

        func = SpeechTrans().visit(func)
        func = BroadComput().visit(func)
        func = DelTrans().rewrite(func)

        return func

def EliminateCommonSubexpr(fskip=None):
    """Eliminate common subexpressions.

    Parameters
    ----------
    fskip: Callable
        The callback function that decides whether an expression should be
        skipped.

    Returns
    -------
    ret : tvm.transform.Pass
        The registered pass that eliminates common subexpressions.
    """
    return _ffi_api.EliminateCommonSubexpr(fskip)

@function_pass(opt_level=1, required=["InferType"])
class DivideToLut:
    def __init__(self, targets=['cpu', 'apu']):
        self.targets = targets

    @do_runing(lambda:True)
    def transform_function(self, func, mod, ctx):
        if 'apu' not in self.targets:
            return func
        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)

        class DivideSqrtRewrite(tvm.relay.ExprMutator):
            def visit_call(self, call):
                import lyngor as lyn
                if call.op.name == "divide":#仅输入全为正数时生效
                    input = call.args[0]
                    sqrt = call.args[1]
                    in_shape1 = infer_shape(input)
                    in_shape2 = infer_shape(sqrt)

                    if in_shape1 == in_shape2 and isinstance(sqrt, tvm.relay.Call) and sqrt.op == tvm.relay.op.get("sqrt"):
                        y = sqrt.args[0]
                        allint16 = list(range(65536 // 2 - 1))
                        alluint16 = np.array(allint16).astype(np.uint16)
                        alluint16.dtype = np.float16
                        test_list = (1.0 / np.sqrt(alluint16)).astype(np.float16)
                        output = lyn.apu.Sswap(relay.const(test_list), y)
                        output = relay.cast(output, 'float32')
                        new_call = relay.multiply(input, output)
                        return self.visit_call(new_call)

                new_fn = self.visit(call.op)
                new_args = [self.visit(arg) for arg in call.args]
                return tvm.relay.Call(new_fn, new_args, call.attrs)

        class DivideRewrite(tvm.relay.ExprMutator):
            def visit_call(self, call):
                import lyngor as lyn
                if call.op.name == "divide":#仅输入全为正数时生效
                    input = call.args[0]
                    allint16 = list(range(65536 // 2 - 1))
                    alluint16 = np.array(allint16).astype(np.uint16)
                    alluint16.dtype = np.float16
                    test_list = (1.0 / alluint16).astype(np.float16)
                    output = lyn.apu.Sswap(relay.const(test_list), call.args[1])
                    output = relay.cast(output, 'float32')
                    new_call = relay.multiply(input, output)
                    return self.visit_call(new_call)

                new_fn = self.visit(call.op)
                new_args = [self.visit(arg) for arg in call.args]
                return tvm.relay.Call(new_fn, new_args, call.attrs)

        func = DivideSqrtRewrite().visit(func)
        # func = DivideRewrite().visit(func)
        return func

@function_pass(opt_level=1, required=["InferType"])
class ExpToFit:
    """
    采用apu.mfit近似exp计算
    """
    def __init__(self):
        pass

    @do_runing(lambda:True)
    def transform_function(self, func, mod, ctx):
        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)

        class ExpMutator(tvm.relay.ExprMutator):
            def visit_call(self, call):
                import lyngor as lyn
                if call.op.name == "exp":#仅输入全为负数时生效
                    x = call.args[0]
                    y = lyn.apu.mfit(x, th0=0, th1=10.39, const0=15, const1=-1.442, else0=0, cfg=0xc, mask=0x7fff)
                    y = lyn.apu.cast2(y, 'uint16', exp=10)
                    y = lyn.apu.recast(y, 'float16')
                    y = relay.cast(y, 'float32')
                    return self.visit_call(y)

                new_fn = self.visit(call.op)
                new_args = [self.visit(arg) for arg in call.args]
                return tvm.relay.Call(new_fn, new_args, call.attrs)

        class GeluMutator(tvm.relay.ExprMutator):
            def visit_call(self, call):
                import lyngor as lyn
                if call.op.name == "lyn_Sswap":
                    x = call.args[1]
                    allGeludata = call.args[0]
                    shape = infer_shape(allGeludata)[0]
                    if shape == 65536:
                        y = lyn.apu.mfit(x, th0=-0.6, th1=0, const0=0.421, const1=0.06756, const2=0.5024, const3=0, else0=0, else1=1, cfg=10, mask=0xffff)
                        y = lyn.apu.mfit(y, th0=-2, th1=-0.6, const0=0.01943, const1=0.04633, const2=-0.1808, else0=0, else1=1, cfg=9, mask=0xffff)
                        y = lyn.apu.mfit(y, th0=0, th1=65535, const0=-0.0798, const1=1.01, else0=0, else1=1, cfg=8, mask=0xffff)
                        y = lyn.apu.mfit(y, th0=-65535, th1=-2, const0=0, const1=0, const2=0, else0=0, else1=1, cfg=8, mask=0xffff)
                        y = relay.cast(y, 'float32')
                        return self.visit_call(y)

                new_fn = self.visit(call.op)
                new_args = [self.visit(arg) for arg in call.args]
                return tvm.relay.Call(new_fn, new_args, call.attrs)

        func = ExpMutator().visit(func)
        func = GeluMutator().visit(func)

        return func

@function_pass(opt_level=1, required=["InferType"])
class MulToConv:
    def __init__(self):
        pass

    @do_runing(lambda:True)
    def transform_function(self, func, mod, ctx):
        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)

        class MulRewrite(tvm.relay.ExprMutator):
            def visit_call(self, call):
                import lyngor as lyn
                # if call.op.name == "multiply":
                #     lsh = call.args[0]
                #     rsh = call.args[1]
                #     import pdb;pdb.set_trace()
                #     lsh_shape = infer_shape(lsh)
                #     rsh_shape = infer_shape(rsh)
                #     if len(lsh_shape) == 4 and len(lsh_shape) == len(rsh_shape) and \
                #     lsh_shape[:3] == rsh_shape[:3] and rsh_shape[-1] == 1 and lsh_shape[-1] != 1:
                #         weight = np.ones(lsh_shape[-1], 'float32').reshape(lsh_shape[-1], 1, 1, 1)
                #         weight = relay.const(weight)
                #         conv = relay.nn.conv2d(rsh, weight, data_layout='NHWC', kernel_layout='OHWI')
                #         # new_call = relay.nn.batch_matmul(lsh, conv)
                #         return conv

                if call.op.name == "add":
                    lsh = call.args[0]
                    rsh = call.args[1]

                    lsh_shape = infer_shape(lsh)
                    rsh_shape = infer_shape(rsh)
                    if not isinstance(lsh, relay.expr.Constant) and not isinstance(rsh, relay.expr.Constant) and \
                    len(lsh_shape) == 4 and len(lsh_shape) == len(rsh_shape) and lsh_shape[:3] == rsh_shape[:3]:

                        if rsh_shape[-1] == 1 and lsh_shape[-1] != 1:
                            weight = np.ones(lsh_shape[-1], 'float32').reshape(lsh_shape[-1], 1, 1, 1)
                            weight = relay.const(weight)
                            rsh = relay.nn.conv2d(rsh, weight, data_layout='NHWC', kernel_layout='OHWI')

                        N, H, W, C = lsh_shape
                        lsh = relay.reshape(lsh, (N*H, 1, W*C // 32, 32))
                        rsh = relay.reshape(rsh, (N*H, 1, W*C // 32, 32))
                        conv_input = relay.concatenate([lsh, rsh], axis=1)
                        weight_param = np.eye(32, dtype='float32').reshape(32, 32, 1, 1)
                        weight_param = np.concatenate([weight_param, weight_param], axis=3)
                        weight_param = weight_param.transpose([0, 3, 2, 1])
                        weight_param = relay.const(weight_param)
                        new_conv = relay.nn.conv2d(conv_input, weight_param, data_layout='NHWC', kernel_layout='OHWI', dilation=[1, 1])
                        new_conv = relay.reshape(new_conv, (N, H, W, C))
                        return self.visit(new_conv)

                if call.op.name == 'subtract':
                    lsh = call.args[0]
                    rsh = call.args[1]
                    lsh_shape = infer_shape(lsh)
                    rsh_shape = infer_shape(rsh)
                    if not isinstance(lsh, relay.expr.Constant) and not isinstance(rsh, relay.expr.Constant) and \
                    len(lsh_shape) == 4 and len(lsh_shape) == len(rsh_shape) and lsh_shape[:3] == rsh_shape[:3]:
                        if  rsh_shape[-1] == 1 and lsh_shape[-1] != 1:
                            weight = np.ones(lsh_shape[-1], 'float32').reshape(lsh_shape[-1], 1, 1, 1)
                            weight = relay.const(weight)
                            rsh = relay.nn.conv2d(rsh, weight, data_layout='NHWC', kernel_layout='OHWI')

                        N, H, W, C = lsh_shape
                        lsh = relay.reshape(lsh, (N*H, 1, W*C // 32, 32))
                        rsh = relay.reshape(rsh, (N*H, 1, W*C // 32, 32))
                        conv_input = relay.concatenate([lsh, rsh], axis=1)
                        weight_param = np.eye(32, dtype='float32').reshape(32, 32, 1, 1)
                        weight_param = np.concatenate([weight_param, (-1 * weight_param)], axis=3)
                        weight_param = weight_param.transpose([0, 3, 2, 1])
                        weight_param = relay.const(weight_param)
                        new_conv = relay.nn.conv2d(conv_input, weight_param, data_layout='NHWC', kernel_layout='OHWI', dilation=[1, 1])
                        new_conv = relay.reshape(new_conv, (N, H, W, C))
                        return self.visit(new_conv)

                new_fn = self.visit(call.op)
                new_args = [self.visit(arg) for arg in call.args]
                return tvm.relay.Call(new_fn, new_args, call.attrs)

        func = MulRewrite().visit(func)
        return func

@function_pass(opt_level=1, required=["InferType"])
class Takeoptoapu:
    def __init__(self):
        pass

    @do_runing(lambda:True)
    def transform_function(self, func, mod, ctx):
        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)

        class Takeoptoapu(tvm.relay.ExprMutator):
            def visit_call(self, call):
                import lyngor as lyn
                if call.op.name == "take":
                    input = call.args[0]
                    ins = call.args[1]
                    axis = call.attrs['axis']
                    if axis == 1 and isinstance(input, relay.expr.Call) and input.op == tvm.relay.op.get("squeeze") \
                    and isinstance(ins, relay.expr.Call) and ins.op == tvm.relay.op.get("add"):
                        cast = ins.args[0]
                        const = ins.args[1]
                        if isinstance(const, relay.expr.Constant) and isinstance(cast, relay.expr.Call) and cast.op == tvm.relay.op.get("cast") \
                        and cast.attrs.dtype == 'int32':
                            import lyngor as lyn
                            new_cast = relay.cast(cast.args[0], 'float16')
                            new_const = relay.cast(const, 'float16')
                            ins_shape = infer_shape(ins)
                            new_ins = relay.add(new_cast, new_const)
                            new_ins = relay.cast(new_ins, 'uint16')
                            new_ins = lyn.apu.recast(new_ins, 'float16')
                            new_ins = relay.reshape(new_ins, (1, -1))
                            batch = infer_shape(input)[0]
                            if batch > 1:
                                new_inses = []
                                for i in range(batch):
                                    new_inses.append(new_ins)
                                new_ins = relay.concatenate(new_inses, axis=0)
                            new_take = lyn.apu.Sswap(input, new_ins)
                            new_take = relay.reshape(new_take, (batch, -1))
                            return self.visit(new_take)

                if call.op == tvm.relay.op.get("nn.log_softmax"):
                    # import pdb; pdb.set_trace()
                    input = call.args[0]
                    max_elem = relay.max(input, axis=-1, keepdims=True)
                    new_sub = relay.subtract(input, max_elem)
                    e = relay.exp(new_sub)
                    new_sum = relay.sum(e, axis=-1, keepdims=True)
                    new_log = relay.log(new_sum)
                    new_out = relay.subtract(input, max_elem)
                    new_out = relay.subtract(new_out, new_log)

                    # new_call = relay.nn.softmax(input)
                    # new_call = relay.log(new_call)
                    return self.visit(new_out)

                new_fn = self.visit(call.op)
                new_args = [self.visit(arg) for arg in call.args]
                return tvm.relay.Call(new_fn, new_args, call.attrs)

        func = Takeoptoapu().visit(func)
        return func

@function_pass(opt_level=1, required=["InferType"])
class topkdivide:
    @do_runing(lambda:True)
    def transform_function(self, func, mod, ctx):
        class topkdivideRewrite(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(topkdivideRewrite, self).__init__()

                self.input = wildcard()

                self.conv1_weight = is_constant()
                self.conv2_weight = is_constant()

                self.divide_const = is_constant()

                # self.reshape = is_op('reshape')(self.input)
                self.abs = is_op('abs')(self.input)
                self.topk = is_op('topk')(self.abs)
                self.divide = is_op('divide')(self.input, self.topk)
                self.conv1 = is_op('nn.conv2d')(self.divide, self.conv1_weight)

                self.mul1 = is_op('multiply')(self.conv1, self.conv1)
                self.conv2 = is_op('nn.conv2d')(self.mul1, self.conv2_weight)
                self.mul2 = is_op('multiply')(self.topk, self.topk)
                self.divide2 = is_op('divide')(self.divide_const, self.mul2)
                self.add2 = is_op('add')(self.conv2, self.divide2)
                self.sqrt = is_op('sqrt')(self.add2)
                self.divide3 = is_op('divide')(self.conv1, self.sqrt)
                self.pattern = self.divide3


            def callback(self, pre, post, node_map):

                # import pdb; pdb.set_trace()
                input = node_map[self.input][0]
                new_conv1_weight = node_map[self.conv1_weight][0]
                new_conv2_weight = node_map[self.conv2_weight][0]
                new_mul_const = node_map[self.divide_const][0]

                conv1 = node_map[self.conv1][0]
                conv2 = node_map[self.conv2][0]


                import lyngor as lyn
                new_abs = relay.abs(input)
                new_topk = relay.topk(new_abs, axis=-1, ret_type="values")
                allint16 = list(range(65536 // 2 - 1))
                alluint16 = np.array(allint16).astype(np.uint16)
                alluint16.dtype = np.float16
                test_list = (1.0 / alluint16).astype(np.float16)

                new_sswap = lyn.apu.Sswap(relay.const(test_list), new_topk)
                new_cast = relay.cast(new_sswap, "float32")
                new_mul1 = relay.multiply(input, new_cast)
                new_conv1 = relay.nn.conv2d(new_mul1, new_conv1_weight, strides=conv1.attrs["strides"], padding=conv1.attrs["padding"], dilation=conv1.attrs["dilation"],
                                groups=conv1.attrs["groups"], kernel_size=conv1.attrs["kernel_size"], channels=conv1.attrs["channels"], data_layout=conv1.attrs["data_layout"],
                                kernel_layout=conv1.attrs["kernel_layout"],is_depthwise=conv1.attrs["is_depthwise"])

                new_mul2 = relay.multiply(new_conv1, new_conv1)
                new_conv2 = relay.nn.conv2d(new_mul2, new_conv2_weight, strides=conv2.attrs["strides"], padding=conv2.attrs["padding"], dilation=conv2.attrs["dilation"],
                                groups=conv2.attrs["groups"], kernel_size=conv2.attrs["kernel_size"], channels=conv2.attrs["channels"], data_layout=conv2.attrs["data_layout"],
                                kernel_layout=conv2.attrs["kernel_layout"],is_depthwise=conv2.attrs["is_depthwise"])
                new_mul3 = relay.multiply(new_cast, new_cast)
                new_mul4 = relay.multiply(new_mul_const, new_mul3)
                new_add2 = relay.add(new_conv2, new_mul4)
                new_sqrt = relay.sqrt(new_add2)
                new_divide1 = relay.divide(new_conv1, new_sqrt)
                return new_divide1

        # import pdb; pdb.set_trace()
        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)
        func = topkdivideRewrite().rewrite(func)
        return func

@function_pass(opt_level=1, required=["InferType"])
class gelutolut:
    @do_runing(lambda:True)
    def transform_function(self, func, mod, ctx):
        class gelutolutRewrite(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(gelutolutRewrite, self).__init__()

                self.input = wildcard()
                self.const1 = is_constant()
                self.const2 = is_constant()
                self.const3 = is_constant()

                # Graph
                self.mul1 = is_op('multiply')(self.input, self.const1)
                self.erf = is_op('erf')(self.mul1)
                self.mul2 = is_op('multiply')(self.erf, self.const2)
                self.add = is_op('add')(self.const3, self.mul2)
                self.mul3 = is_op('multiply')(self.input, self.add)
                self.pattern =  self.mul3

            def callback(self, pre, post, node_map):
                # import pdb; pdb.set_trace()
                input = node_map[self.input][0]
                const1 = node_map[self.const1][0]
                const2 = node_map[self.const2][0]
                const3 = node_map[self.const3][0]

                if np.all(np.abs(const1.data.asnumpy() - 0.70710677) < 0.0001) == False:
                    return post
                if np.all(np.abs(const2.data.asnumpy() - 0.5) < 0.0001) == False:
                    return post
                if np.all(np.abs(const3.data.asnumpy() - 0.5) < 0.0001) == False:
                    return post

                dtype = relay.frontend.common.infer_type(input).checked_type.dtype
                import lyngor as lyn
                import torch

                allint16 = list(range(65536))
                alluint16 = np.array(allint16).astype(np.uint16)
                alluint16.dtype = np.float16
                allGeludata = torch.nn.GELU()(torch.tensor(alluint16).float()).numpy()
                input = relay.cast(input, "float16")
                # import pdb; pdb.set_trace()
                output = lyn.apu.Sswap(relay.const(allGeludata), input)
                new_call = relay.cast(output, dtype)
                return new_call

        class RemoveCast(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(RemoveCast, self).__init__()

                self.input = wildcard()
                self.const1 = is_constant()

                self.cast1 = is_op('cast')(self.input)
                self.lyn_Sswap = is_op('lyn_Sswap')(self.const1, self.cast1)
                self.cast2 = is_op('cast')(self.lyn_Sswap)
                self.pattern = self.cast2

            def callback(self, pre, post, node_map):
                # import pdb; pdb.set_trace()
                input = node_map[self.input][0]
                const1 = node_map[self.const1][0]

                import lyngor as lyn
                new_cast1 = relay.cast(input, "float16")
                new_lyn_Sswap = lyn.apu.Sswap(const1, new_cast1)
                return new_lyn_Sswap

        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)
        func = gelutolutRewrite().rewrite(func)
        func = RemoveCast().rewrite(func)
        return func

@function_pass(opt_level=1, required=["InferType"])
class Softmaxreplace:
    @do_runing(lambda:True)
    def transform_function(self, func, mod, ctx):
        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)

        class Softmaxrewrite(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(Softmaxrewrite, self).__init__()
                # Data
                self.input = wildcard()

                # Graph
                self.gmax = is_op('max')(self.input)
                self.gsubtract = is_op('subtract')(self.input, self.gmax)
                self.gexp = is_op('exp')(self.gsubtract)
                self.gsum = is_op('sum')(self.gexp)
                self.gout = is_op('divide')(self.gexp, self.gsum)

                self.pattern = self.gout

            def callback(self, pre, post, node_map):

                input = node_map[self.input][0]

                new_softmax = relay.nn.softmax(input)
                return new_softmax

        class Softmaxrewrite2(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(Softmaxrewrite2, self).__init__()

                # Data
                self.input = wildcard()
                self.conv_weight = is_constant()

                self.max = is_op('max')(self.input)
                self.reshape1 = is_op('reshape')(self.max)
                self.conv = is_op('nn.conv2d')(self.reshape1, self.conv_weight)
                self.reshape2 = is_op('reshape')(self.conv)
                self.add = is_op('add')(self.input, self.reshape2)
                self.exp = is_op('exp')(self.add)
                self.sum = is_op('sum')(self.exp)
                self.divide = is_op('divide')(self.exp, self.sum)
                self.pattern = self.divide

            def callback(self, pre, post, node_map):
                input = node_map[self.input][0]

                new_softmax = relay.nn.softmax(input)
                return new_softmax

        func = Softmaxrewrite().rewrite(func)
        func = Softmaxrewrite2().rewrite(func)
        return func

@function_pass(opt_level=1, required=["InferType"])
class addtosubtract:
    @do_runing(lambda:True)
    def transform_function(self, func, mod, ctx):
        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)
        class addtosubtract1(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(addtosubtract1, self).__init__()

                # Data
                self.input = wildcard()

                self.conv_const = is_constant()

                self.reshape1 = is_op('reshape')(self.input)
                self.reshape2 = is_op('reshape')(self.input)

                self.maxpool1 = is_op('nn.max_pool2d')(self.reshape2)
                self.reshape3 = is_op('reshape')(self.maxpool1)
                self.maxpool2 = is_op('nn.max_pool2d')(self.reshape3)
                self.reshape4 = is_op('reshape')(self.maxpool2)
                self.maxpool3 = is_op('nn.max_pool2d')(self.reshape4)
                self.conv = is_op('nn.conv2d')(self.maxpool3, self.conv_const)
                self.reshape5 = is_op('reshape')(self.conv)

                self.add = is_op('add')(self.reshape1, self.reshape5)
                self.reshape6 = is_op('reshape')(self.add)
                self.pattern = self.reshape6

            def callback(self, pre, post, node_map):

                # import pdb; pdb.set_trace()
                input = node_map[self.input][0]
                pool1 = node_map[self.maxpool1][0]
                pool2 = node_map[self.maxpool2][0]
                pool3 = node_map[self.maxpool3][0]
                conv_const = node_map[self.conv_const][0]
                conv = node_map[self.conv][0]

                shape1 = node_map[self.reshape2][0].attrs['newshape']
                shape2 = node_map[self.reshape3][0].attrs['newshape']
                shape3 = node_map[self.reshape4][0].attrs['newshape']
                # shape4 = node_map[self.reshape4][0].attrs['newshape']

                new_reshape1 = relay.reshape(input, shape1)
                new_maxpool1 = relay.nn.max_pool2d(new_reshape1,  pool1.attrs['pool_size'], pool1.attrs['strides'], pool1.attrs['padding'], pool1.attrs['layout'], pool1.attrs['ceil_mode'])
                new_reshape2 = relay.reshape(new_maxpool1, shape2)
                new_maxpool2 = relay.nn.max_pool2d(new_reshape2,  pool2.attrs['pool_size'], pool2.attrs['strides'], pool2.attrs['padding'], pool2.attrs['layout'], pool2.attrs['ceil_mode'])
                new_reshape3 = relay.reshape(new_maxpool2, shape3)
                new_maxpool3 = relay.nn.max_pool2d(new_reshape3,  pool3.attrs['pool_size'], pool3.attrs['strides'], pool3.attrs['padding'], pool3.attrs['layout'], pool3.attrs['ceil_mode'])
                new_reshape4 = relay.reshape(new_maxpool3, (1, 12, 128, 1))
                new_conv = relay.nn.conv2d(new_reshape4, conv_const, strides=conv.attrs["strides"], padding=conv.attrs["padding"], dilation=conv.attrs["dilation"],
                                groups=conv.attrs["groups"], kernel_size=[1, 1],
                                data_layout=conv.attrs["data_layout"],kernel_layout=conv.attrs["kernel_layout"],is_depthwise=conv.attrs["is_depthwise"])
                new_subtract = relay.subtract(new_conv, input)

                return new_subtract

        class addtosubtract2(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(addtosubtract2, self).__init__()

                # Data
                self.input = wildcard()
                self.conv_const = is_constant()
                # import pdb; pdb.set_trace()
                self.reshape1 = is_op('reshape')(self.input)
                self.maxpool1 = is_op('nn.max_pool2d')(self.reshape1)
                self.reshape2 = is_op('reshape')(self.maxpool1)
                self.maxpool2 = is_op('nn.max_pool2d')(self.reshape2)
                self.reshape3 = is_op('reshape')(self.maxpool2)
                self.maxpool3 = is_op('nn.max_pool2d')(self.reshape3)
                self.reshape4 = is_op('reshape')(self.maxpool3)
                self.subtract = is_op('subtract')(self.input, self.reshape4)
                self.exp = is_op('exp')(self.subtract)
                self.reshape5 = is_op('reshape')(self.exp)
                self.conv = is_op('nn.conv2d')(self.reshape5, self.conv_const)
                self.reshape6 = is_op('reshape')(self.conv)
                self.divide = is_op('divide')(self.exp, self.reshape6)
                self.pattern = self.divide

            def callback(self, pre, post, node_map):

                # import pdb; pdb.set_trace()
                input = node_map[self.input][0]
                new_softmax = relay.nn.softmax(input)
                return new_softmax

        # import pdb; pdb.set_trace()
        func = addtosubtract1().rewrite(func)
        func = addtosubtract2().rewrite(func)
        return func

@function_pass(opt_level=1, required=["InferType"])
class SliceToSpacetodepthTransform:

    @do_runing(lambda:True)
    def transform_function(self, func, mod, ctx):
        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)

        class TransUp(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(TransUp, self).__init__()
                self.input = wildcard()
                self.const = is_constant()
                self.mul = is_op('multiply')(self.input, self.const)
                self.cast = is_op('lyn_cast2')(self.mul)
                self.pattern = is_op('layout_transform')(self.cast)
            
            def callback(self, pre, post, node_map):
                
                inputs = node_map[self.input][0]
                const = node_map[self.const][0]
                cast = node_map[self.cast][0]
                s = relay.layout_transform(inputs, "NCHW", "NHWC")
                s = relay.multiply(s, relay.reshape(const, [-1, 1]))
                import lyngor
                import pdb; pdb.set_trace()

                return lyngor.apu.cast2(s, cast.attrs["dtype"])


        class SliceToSpacetodepthTransform(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(SliceToSpacetodepthTransform, self).__init__()
                # import pdb;pdb.set_trace()
                self.input_0 = wildcard()
                self.input_1 = is_op('strided_slice')(self.input_0, is_constant(), is_constant(), is_constant())
                self.input_2 = is_op('strided_slice')(self.input_0, is_constant(), is_constant(), is_constant())
                self.input_3 = is_op('strided_slice')(self.input_0, is_constant(), is_constant(), is_constant())
                self.input_4 = is_op('strided_slice')(self.input_0, is_constant(), is_constant(), is_constant())
                
                self.trans_1 = is_op('layout_transform')(self.input_1)
                self.trans_2 = is_op('layout_transform')(self.input_2)
                self.trans_3 = is_op('layout_transform')(self.input_3)
                self.trans_4 = is_op('layout_transform')(self.input_4)
                
                self.inputs = is_tuple([self.trans_1, self.trans_2, self.trans_3, self.trans_4])
                self.pattern = is_op('layout_transform')(is_op('concatenate')(self.inputs))

            def get_stride(self, call):
                return tuple([i.value for i in call.attrs['strides']])

            def get_end(self, call):
                return tuple([i.value for i in call.attrs['end']])

            def get_begin(self, call, layout):
                begin = tuple([i.value for i in call.attrs['begin']])
                return (begin[layout.find("H")], begin[layout.find("W")])

            def gen_weight(self, slice_begin, in_channel):
                slice_list = [(0,0), (0,1), (1,0), (1,1)]
                weight_list = [(1,0,0,0), (0,1,0,0), (0,0,1,0), (0,0,0,1)]
                weight_oi = np.eye(in_channel).reshape([in_channel, in_channel, 1, 1])
                weight_hw = np.array(weight_list[slice_list.index(slice_begin)]).reshape([2,2])
                weight = weight_oi * weight_hw
                return weight

            def callback(self, pre, post, node_map):
                shape = relay.frontend.common.infer_shape(pre.args[0].args[0][0].args[0].args[0])
                if len(set([self.get_stride(pre.args[0].args[0][0].args[0]), self.get_stride(pre.args[0].args[0][1].args[0]),
                        self.get_stride(pre.args[0].args[0][2].args[0]), self.get_stride(pre.args[0].args[0][3].args[0])])) != 1:
                    return post
                elif len(set([self.get_end(pre.args[0].args[0][0].args[0]), self.get_end(pre.args[0].args[0][1].args[0]),
                        self.get_end(pre.args[0].args[0][2].args[0]), self.get_end(pre.args[0].args[0][3].args[0])])) != 1:
                    return post
                elif len(shape) != 4:
                    return post
                elif self.get_stride(pre.args[0].args[0][0].args[0]).count(2) > 2:
                    return post
                strides = self.get_stride(pre.args[0].args[0][0].args[0])
                if strides[2] == strides[3] == 2:
                    layout = "NCHW"
                elif strides[1] == strides[2] == 2:
                    layout = "NHWC"
                else:
                    return post
                if (self.get_begin(pre.args[0].args[0][0].args[0], layout), self.get_begin(pre.args[0].args[0][1].args[0], layout), self.get_begin(pre.args[0].args[0][2].args[0], layout),
                    self.get_begin(pre.args[0].args[0][3].args[0], layout)) == ((0,0), (0,1), (1,0), (1,1)):
                    data = pre.args[0].args[0][0].args[0].args[0] if layout == "NHWC" else relay.layout_transform(pre.args[0].args[0][0].args[0].args[0], "NCHW", "NHWC")
                    tmp_out = relay.nn.space_to_depth(data, 2, "NHWC")
                    return tmp_out if layout == "NHWC" else relay.layout_transform(tmp_out, "NHWC", "NCHW")
                elif set([self.get_begin(pre.args[0].args[0][0].args[0], layout), self.get_begin(pre.args[0].args[0][1].args[0], layout), self.get_begin(pre.args[0].args[0][2].args[0], layout),
                    self.get_begin(pre.args[0].args[0][3].args[0], layout)]) == set([(0,0), (1,0), (0,1), (1,1)]):
                    weight_1 = self.gen_weight(self.get_begin(pre.args[0].args[0][0].args[0], layout), shape[layout.find("C")])
                    weight_2 = self.gen_weight(self.get_begin(pre.args[0].args[0][1].args[0], layout), shape[layout.find("C")])
                    weight_3 = self.gen_weight(self.get_begin(pre.args[0].args[0][2].args[0], layout), shape[layout.find("C")])
                    weight_4 = self.gen_weight(self.get_begin(pre.args[0].args[0][3].args[0], layout), shape[layout.find("C")])
                    weight = np.concatenate([weight_1, weight_2, weight_3, weight_4], axis=0).astype("float32")
                    weight = relay.layout_transform(relay.const(weight), "NCHW", "NHWC")
                    out = relay.nn.conv2d(pre.args[0].args[0][0].args[0].args[0], weight, (2,2), data_layout=layout, kernel_layout="OHWI")
                    return out
                else:
                    return post
        func = TransUp().rewrite(func)
        func = SliceToSpacetodepthTransform().rewrite(func)
        return func

@function_pass(opt_level=1, required=["InferType"])
class QuantizeGeneric:

    @do_runing(lambda:True)
    def transform_function(self, func, mod, ctx):

        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)

        class QuantizeGenericInt4Weight(tvm.relay.ExprMutator):

            def visit_call(self, call):
                if call.op.name == "add":
                    if (isinstance(call.args[0], tvm.relay.expr.Call)
                        and call.args[0].op.name == "reshape"):
                        reshape_op = call.args[0]
                        if (isinstance(reshape_op.args[0], tvm.relay.expr.Call)
                            and reshape_op.args[0].op.name == "multiply"):
                            multiply_op = reshape_op.args[0]
                            if (isinstance(multiply_op.args[0], tvm.relay.expr.Call)
                                and multiply_op.args[0].op.name == "nn.conv2d"):
                                conv2d_op = multiply_op.args[0]
                                nconv2d1 = RelayOpCloner.cloneAndCallOp(conv2d_op, conv2d_op.args[0], conv2d_op.args[1])
                                multiply_op1 = RelayOpCloner.cloneAndCallOp(multiply_op, nconv2d1, multiply_op.args[1])
                                out = RelayOpCloner.cloneAndCallOp(call, multiply_op1, call.args[1])

                                return self.visit(out)

                if call.op.name == "cast":
                    if (isinstance(call.args[0], tvm.relay.expr.Call)
                        and call.args[0].op.name == "clip"):
                        clip_op = call.args[0]
                        if (isinstance(clip_op.args[0], tvm.relay.expr.Call)
                            and clip_op.args[0].op.name == "round"):
                            round_op = clip_op.args[0]
                            import lyngor
                            out = lyngor.apu.cast2(round_op.args[0], dtype=call.attrs['dtype'])

                            return self.visit(out)

                new_fn = self.visit(call.op)
                new_args = [self.visit(arg) for arg in call.args]
                return tvm.relay.Call(new_fn, new_args, call.attrs)

        class QuantizeGenericInt4Weight1(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(QuantizeGenericInt4Weight1, self).__init__()
                self.inp = relay.dataflow_pattern.wildcard()
                self.const0 = is_constant()
                self.const1 = is_constant()
                self.const2 = is_constant()

                # self.ground = is_op('round')(self.inp)
                # self.gclip = is_op('clip')(self.ground)
                # self.cast1 = is_op('cast')(self.gclip)
                self.conv1 = is_op('nn.conv2d')(self.inp, self.const0)
                self.multiply1 = is_op('multiply')(self.conv1, self.const1)
                self.add1 = is_op('add')(self.multiply1, self.const2)
                self.relu1 = is_op('nn.relu')(self.add1)
                self.pattern = self.relu1

            def callback(self, pre, post, node_map):
                input_0 = node_map[self.inp][0]
                const0 = node_map[self.const0][0]
                const1 = node_map[self.const1][0]
                const2 = node_map[self.const2][0]

                conv1 = node_map[self.conv1][0]
                multiply1 = node_map[self.multiply1][0]
                add1 = node_map[self.add1][0]
                relu1 = node_map[self.relu1][0]

                import lyngor
                weight_s = list(lyngor.infer_shape(const0))
                ori_weight = const0.data.asnumpy()
                const_data = fakeInt82RealInt8Convertor().encode(ori_weight.flatten())
                const_data.dtype = 'float16'
                new_w = relay.const(const_data)
                out_s = list(lyngor.infer_shape(relu1))
                conv2d_attrs = conv1.attrs
                assert conv2d_attrs['strides'][0] == conv2d_attrs['strides'][1]
                assert conv2d_attrs['dilation'][0] == conv2d_attrs['dilation'][1]
                in_dtype = lyngor.infer_type(input_0).checked_type.dtype
                out_dtype = lyngor.infer_type(relu1).checked_type.dtype

                parms = [out_s, out_dtype,in_dtype,*weight_s] + [iih.value for iih in conv2d_attrs['padding']] + [conv2d_attrs['strides'][0].value, conv2d_attrs['dilation'][0].value, 1,1,1,0,0]
                out = lyngor.apu.s_conv2d(input_0, new_w, const1, const2, params=parms)

                return out

        class QuantizeGenericInt4Weight2(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(QuantizeGenericInt4Weight2, self).__init__()
                self.inp = relay.dataflow_pattern.wildcard()
                self.const0 = is_constant()
                self.const1 = is_constant()
                self.const2 = is_constant()

                # self.ground = is_op('round')(self.inp)
                # self.gclip = is_op('clip')(self.ground)
                # self.cast1 = is_op('cast')(self.gclip)
                self.conv1 = is_op('nn.conv2d')(self.inp, self.const0)
                self.multiply1 = is_op('multiply')(self.conv1, self.const1)
                self.add1 = is_op('add')(self.multiply1, self.const2)
                self.pattern = self.add1

            def callback(self, pre, post, node_map):
                input_0 = node_map[self.inp][0]
                const0 = node_map[self.const0][0]
                const1 = node_map[self.const1][0]
                const2 = node_map[self.const2][0]

                conv1 = node_map[self.conv1][0]
                multiply1 = node_map[self.multiply1][0]
                add1 = node_map[self.add1][0]

                import lyngor
                weight_s = list(lyngor.infer_shape(const0))
                const_data = fakeInt82RealInt8Convertor().encode(const0.data.asnumpy().flatten())
                const_data.dtype = 'float16'
                new_w = relay.const(const_data)
                out_s = list(lyngor.infer_shape(add1))
                conv2d_attrs = conv1.attrs
                assert conv2d_attrs['strides'][0] == conv2d_attrs['strides'][1]
                assert conv2d_attrs['dilation'][0] == conv2d_attrs['dilation'][1]
                in_dtype = lyngor.infer_type(input_0).checked_type.dtype
                out_dtype = lyngor.infer_type(add1).checked_type.dtype

                parms = [out_s, out_dtype,in_dtype,*weight_s] + [iih.value for iih in conv2d_attrs['padding']] + [conv2d_attrs['strides'][0].value, conv2d_attrs['dilation'][0].value, 1,1,0,0,0]
                out = lyngor.apu.s_conv2d(input_0, new_w, const1, const2, params=parms)

                return out

        class QuantizeGenericInt4Weight3(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(QuantizeGenericInt4Weight3, self).__init__()
                self.inp = relay.dataflow_pattern.wildcard()
                self.const0 = is_constant()

                self.glayout_transform1 = is_op('layout_transform')(self.inp)
                self.multiply1 = is_op('multiply')(self.glayout_transform1, self.const0)
                self.ground = is_op('round')(self.multiply1)
                self.gclip = is_op('clip')(self.ground)
                self.cast1 = is_op('cast')(self.gclip)
                self.glayout_transform2 = is_op('layout_transform')(self.cast1)
                self.pattern = self.glayout_transform2

            def callback(self, pre, post, node_map):
                input_0 = node_map[self.inp][0]
                const0 = node_map[self.const0][0]

                multiply1 = node_map[self.multiply1][0]
                ground = node_map[self.ground][0]
                gclip = node_map[self.gclip][0]
                cast1 = node_map[self.cast1][0]

                import lyngor
                in_shape = list(lyngor.infer_shape(input_0))
                if in_shape[1] == 28 and in_shape[2] == 28 and in_shape[3] == 1:
                    assert np.all(const0.data.asnumpy())
                    scaler = relay.const(const0.data.asnumpy()[0], const0.data.asnumpy().dtype)
                    nmultiply1 = RelayOpCloner.cloneAndCallOp(multiply1, input_0, scaler)
                    nround = relay.round(nmultiply1)
                    nclip = relay.clip(nround, a_min=-127.0, a_max=127.0)
                    out = RelayOpCloner.cloneAndCallOp(cast1, nclip)
                    return out
                else:
                    return post

        class QuantizeGenericInt4Weight4(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(QuantizeGenericInt4Weight4, self).__init__()
                self.inp = relay.dataflow_pattern.wildcard()
                self.const0 = is_constant()
                self.const1 = is_constant()
                self.const2 = is_constant()
                self.const3 = is_constant()

                self.conv1 = is_op('nn.conv2d')(self.inp, self.const0)
                self.multiply1 = is_op('multiply')(self.conv1, self.const1)
                self.add1 = is_op('add')(self.multiply1, self.const2)
                self.relu1 = is_op('nn.relu')(self.add1)
                self.batch_flatten1 = is_op('nn.batch_flatten')(self.relu1)
                self.reshape1 = is_op('reshape')(self.batch_flatten1)
                self.multiply2 = is_op('multiply')(self.reshape1, self.const3)
                self.cast1 = is_op('lyn_cast2')(self.multiply2)
                self.pattern = self.cast1

                # self.ground = is_op('round')(self.multiply2)
                # self.gclip = is_op('clip')(self.ground)
                # self.cast1 = is_op('cast')(self.gclip)

            def callback(self, pre, post, node_map):
                input_0 = node_map[self.inp][0]
                const0 = node_map[self.const0][0]
                const1 = node_map[self.const1][0]
                const2 = node_map[self.const2][0]
                const3 = node_map[self.const3][0]

                conv1 = node_map[self.conv1][0]
                multiply2 = node_map[self.multiply2][0]
                add1 = node_map[self.add1][0]
                cast1 = node_map[self.cast1][0]

                import lyngor
                weight_s = list(lyngor.infer_shape(const0))
                const_data = fakeInt82RealInt8Convertor().encode(const0.data.asnumpy().flatten())
                const_data.dtype = 'float16'
                new_w = relay.const(const_data)
                out_s = list(lyngor.infer_shape(cast1))

                conv2d_attrs = conv1.attrs
                assert conv2d_attrs['strides'][0] == conv2d_attrs['strides'][1]
                assert conv2d_attrs['dilation'][0] == conv2d_attrs['dilation'][1]

                const1_data = const1.data.asnumpy()
                const2_data = const2.data.asnumpy()
                const3_data = const3.data.asnumpy()
                in_dtype = lyngor.infer_type(input_0).checked_type.dtype
                out_dtype = lyngor.infer_type(cast1).checked_type.dtype
                parms = [out_s, out_dtype,in_dtype,*weight_s] + [iih.value for iih in conv2d_attrs['padding']] + [conv2d_attrs['strides'][0].value, conv2d_attrs['dilation'][0].value, 1,1,1,0,1]

                assert np.all(const3_data == const3_data[0])
                if const3_data[0] > 0:
                    new_const1 = relay.const(const1_data * const3_data)
                    new_const2 = relay.const(const2_data * const3_data)
                    out = lyngor.apu.s_conv2d(input_0, new_w, new_const1, new_const2, params=parms)
                else:
                    out = lyngor.apu.s_conv2d(input_0, new_w, const1, const2, const3, params=parms)

                return out

        func = QuantizeGenericInt4Weight().visit(func)
        func = QuantizeGenericInt4Weight4().rewrite(func)
        func = QuantizeGenericInt4Weight3().rewrite(func)
        func = QuantizeGenericInt4Weight1().rewrite(func)
        func = QuantizeGenericInt4Weight2().rewrite(func)
        return func

@function_pass(opt_level=1, required=["InferType"])
class yolov5s6change:

    def __init__(self):
        pass

    @do_runing(lambda:True)
    def transform_function(self, func, mod, ctx):
        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)

        class yolov5s6change(tvm.relay.ExprMutator):

            def visit_call(self, call):
                try:
                    if call.op == tvm.relay.op.get("add") :
                        if isinstance(call.args[0], tvm.relay.expr.Call) and call.args[0].op == tvm.relay.op.get("nn.conv2d"):
                            if isinstance(call.args[1], tvm.relay.expr.Constant) :
                                conv1=call.args[0]
                                add_const1=call.args[1]
                                # if conv1.attrs["channels"]==64:          #卷积限制条件，匹配1处或3处
                                if isinstance(conv1.args[0], tvm.relay.expr.Call) and conv1.args[0].op == tvm.relay.op.get("concatenate"):
                                    concat1=conv1.args[0]
                                    if isinstance(conv1.args[1], tvm.relay.expr.Constant) :
                                        conv1_weight=conv1.args[1]
                                        if isinstance(concat1.args[0], tvm.relay.expr.Tuple):
                                            tuple1=concat1.args[0]
                                            if isinstance(tuple1[0], tvm.relay.expr.Call) and tuple1[0].op == tvm.relay.op.get("image.resize"):
                                                if isinstance(tuple1[1], tvm.relay.expr.Call) and tuple1[1].op == tvm.relay.op.get("multiply"):
                                                    resize1=tuple1[0]
                                                    multiply1=tuple1[1]
                                                    resize_s = list(relay.frontend.common.infer_shape(resize1))
                                                    multiply_s = list(relay.frontend.common.infer_shape(multiply1))
                                                    indices_or_sections = [resize_s[-1], multiply_s[-1]]
                                                    if resize_s[-1] == multiply_s[-1]:
                                                        conv1_weight1,conv1_weight2=relay.split(conv1_weight, 2, 3)
                                                    else:
                                                        import copy
                                                        conv1_weight_s = list(relay.frontend.common.infer_shape(conv1_weight))
                                                        begin1 = [0,0,0,0]
                                                        end1 = copy.deepcopy(conv1_weight_s)
                                                        end1[-1] = indices_or_sections[0]
                                                        begin2 = [0,0,0,0]
                                                        begin2[-1] = indices_or_sections[0]
                                                        end2 = conv1_weight_s
                                                        conv1_weight1 = relay.strided_slice(conv1_weight, begin1, end1)
                                                        conv1_weight2 = relay.strided_slice(conv1_weight, begin2, end2)
                                                    conv1_1 = relay.nn.conv2d(resize1, conv1_weight1, strides=conv1.attrs["strides"], padding=conv1.attrs["padding"],
                                                        dilation=conv1.attrs["dilation"], kernel_size=conv1.attrs["kernel_size"],
                                                        data_layout=conv1.attrs["data_layout"], kernel_layout=conv1.attrs["kernel_layout"], is_depthwise=conv1.attrs["is_depthwise"],
                                                        groups=conv1.attrs["groups"], channels=conv1.attrs["channels"], out_dtype=conv1.attrs["out_dtype"])
                                                    conv1_2 = relay.nn.conv2d(multiply1, conv1_weight2, strides=conv1.attrs["strides"], padding=conv1.attrs["padding"],
                                                        dilation=conv1.attrs["dilation"], kernel_size=conv1.attrs["kernel_size"],
                                                        data_layout=conv1.attrs["data_layout"], kernel_layout=conv1.attrs["kernel_layout"], is_depthwise=conv1.attrs["is_depthwise"],
                                                        groups=conv1.attrs["groups"], channels=conv1.attrs["channels"], out_dtype=conv1.attrs["out_dtype"])
                                                    conv1_out=relay.add(conv1_1, conv1_2)
                                                    out=relay.add(conv1_out,add_const1)

                                                    return self.visit(out)
                                                if isinstance(tuple1[1], tvm.relay.expr.Call) and tuple1[1].op == tvm.relay.op.get("cast"):
                                                    resize1=tuple1[0]
                                                    cast1=tuple1[1]

                                                    conv1_weight1,conv1_weight2=relay.split(conv1_weight, 2, 3)
                                                    conv1_1 = relay.nn.conv2d(resize1, conv1_weight1, strides=conv1.attrs["strides"], padding=conv1.attrs["padding"],
                                                        dilation=conv1.attrs["dilation"], kernel_size=conv1.attrs["kernel_size"],
                                                        data_layout=conv1.attrs["data_layout"], kernel_layout=conv1.attrs["kernel_layout"], is_depthwise=conv1.attrs["is_depthwise"],
                                                        groups=conv1.attrs["groups"], channels=conv1.attrs["channels"], out_dtype=conv1.attrs["out_dtype"])
                                                    conv1_2 = relay.nn.conv2d(cast1, conv1_weight2, strides=conv1.attrs["strides"], padding=conv1.attrs["padding"],
                                                        dilation=conv1.attrs["dilation"], kernel_size=conv1.attrs["kernel_size"],
                                                        data_layout=conv1.attrs["data_layout"], kernel_layout=conv1.attrs["kernel_layout"], is_depthwise=conv1.attrs["is_depthwise"],
                                                        groups=conv1.attrs["groups"], channels=conv1.attrs["channels"], out_dtype=conv1.attrs["out_dtype"])
                                                    conv1_out=relay.add(conv1_1, conv1_2)
                                                    out=relay.add(conv1_out,add_const1)

                                                    return self.visit(out)
                except:
                    pass

                new_fn = self.visit(call.op)
                new_args = [self.visit(arg) for arg in call.args]
                return tvm.relay.Call(new_fn, new_args, call.attrs)

        return yolov5s6change().visit(func)

@function_pass(opt_level=1, required=["InferType"])
class yolov5x6:
    @do_runing(lambda:True)
    def transform_function(self, func, mod, ctx):
        class yolov5x6(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(yolov5x6, self).__init__()
                # Data
                self.var = wildcard()

                self.layout0=is_op('layout_transform')(self.var)
                self.sigmoid0 = is_op('sigmoid')(self.layout0)
                self.mul0 = is_op('multiply')(self.sigmoid0, self.layout0)
                self.layout1=is_op('layout_transform')(self.mul0)
                self.pattern=self.layout1

            def callback(self, pre, post, node_map):
                input_0 = node_map[self.layout0][0].args[0]
                newsigmoid=relay.sigmoid(input_0)
                newmul=relay.multiply(newsigmoid,input_0)
                return newmul

        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)
        return yolov5x6().rewrite(func)

@function_pass(opt_level=1, required=["InferType"])
class yolov6t_concat_conv:
    @do_runing(lambda:True)
    def transform_function(self, func, mod, ctx):
        class yolov6t_concat_conv(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(yolov6t_concat_conv, self).__init__()
                # Data
                self.var = wildcard()
                self.mul_const0 = is_constant()
                self.mul_const1 = is_constant()
                self.mul_const2 = is_constant()
                self.weight_0 = is_constant()
                self.weight_1 = is_constant()
                self.weight_2 = is_constant()
                self.weight_3 = is_constant()
                self.weight_4 = is_constant()
                self.weight_5 = is_constant()
                self.weight_6 = is_constant()
                self.add_const0 = is_constant()
                self.add_const1 = is_constant()
                self.add_const2 = is_constant()
                self.add_const3 = is_constant()
                self.add_const4 = is_constant()
                self.add_const5 = is_constant()
                self.add_const6 = is_constant()
                self.add_const7 = is_constant()
                self.add_const8 = is_constant()

                self.mul0 = is_op('multiply')(self.var, self.mul_const0)
                self.conv0 = is_op('nn.conv2d')(self.mul0, self.weight_0)
                self.add0 = is_op('add')(self.conv0, self.add_const0)
                self.add1 = is_op('add')(self.conv0, self.add_const1)
                self.clip0 = is_op('clip')(self.add1)
                self.mul1 = is_op('multiply')(self.add0, self.clip0)
                self.mul2 = is_op('multiply')(self.mul1, self.mul_const1)

                self.conv1 = is_op('nn.conv2d')(self.mul0, self.weight_1)
                self.add2 = is_op('add')(self.conv1, self.add_const2)
                self.add3 = is_op('add')(self.conv1, self.add_const3)
                self.clip1 = is_op('clip')(self.add3)
                self.mul3 = is_op('multiply')(self.add2, self.clip1)
                self.mul4 = is_op('multiply')(self.mul3, self.mul_const2)

                self.conv2 = is_op('nn.conv2d')(self.mul2, self.weight_2)
                self.add4 = is_op('add')(self.conv2, self.add_const4)
                self.sigmoid0 = is_op('sigmoid')(self.add4)

                self.conv3 = is_op('nn.conv2d')(self.mul2, self.weight_3)
                self.add5 = is_op('add')(self.conv3, self.add_const5)
                self.sigmoid1 = is_op('sigmoid')(self.add5)

                self.conv4 = is_op('nn.conv2d')(self.mul2, self.weight_4)
                self.add6 = is_op('add')(self.conv4, self.add_const6)

                self.conv5 = is_op('nn.conv2d')(self.mul2, self.weight_5)
                self.add7 = is_op('add')(self.conv5, self.add_const7)

                self.conv6 = is_op('nn.conv2d')(self.mul4, self.weight_6)
                self.add8 = is_op('add')(self.conv6, self.add_const8)
                self.sigmoid4 = is_op('sigmoid')(self.add8)

                self.tuple = is_tuple([self.add6, self.sigmoid0, self.sigmoid4, self.add7, self.sigmoid1])
                self.concat = is_op('concatenate')(self.tuple)
                self.cast = is_op('cast')(self.concat)
                self.pattern = self.cast

            def callback(self, pre, post, node_map):
                input_0 = node_map[self.mul0][0].args[0]
                conv0 = node_map[self.conv0][0]
                conv1 = node_map[self.conv1][0]
                conv2 = node_map[self.conv2][0]
                conv4 = node_map[self.conv4][0]
                conv6 = node_map[self.conv6][0]

                new_mul0 = relay.multiply(input_0, node_map[self.mul_const0][0])
                new_conv0 = relay.nn.conv2d(new_mul0, node_map[self.weight_0][0], strides=conv0.attrs["strides"], padding=conv0.attrs["padding"],
                                                        dilation=conv0.attrs["dilation"], kernel_size=conv0.attrs["kernel_size"],
                                                        data_layout=conv0.attrs["data_layout"], kernel_layout=conv0.attrs["kernel_layout"], is_depthwise=conv0.attrs["is_depthwise"],
                                                        groups=conv0.attrs["groups"], channels=conv0.attrs['channels'], out_dtype=conv0.attrs["out_dtype"])
                new_add0 = relay.add(new_conv0, node_map[self.add_const0][0])
                new_add1 = relay.add(new_conv0, node_map[self.add_const1][0])
                new_clip0 = relay.clip(new_add1, a_min=node_map[self.clip0][0].attrs["a_min"],a_max=node_map[self.clip0][0].attrs["a_max"])
                new_mul1 = relay.multiply(new_add0, new_clip0)
                new_mul2 = relay.multiply(new_mul1, node_map[self.mul_const1][0])

                new_conv1 = relay.nn.conv2d(new_mul0, node_map[self.weight_1][0], strides=conv1.attrs["strides"], padding=conv1.attrs["padding"],
                                                        dilation=conv1.attrs["dilation"], kernel_size=conv1.attrs["kernel_size"],
                                                        data_layout=conv1.attrs["data_layout"], kernel_layout=conv1.attrs["kernel_layout"], is_depthwise=conv1.attrs["is_depthwise"],
                                                        groups=conv1.attrs["groups"], channels=conv1.attrs['channels'], out_dtype=conv1.attrs["out_dtype"])
                new_add2 = relay.add(new_conv1, node_map[self.add_const2][0])
                new_add3 = relay.add(new_conv1, node_map[self.add_const3][0])
                new_clip1 = relay.clip(new_add3, a_min=node_map[self.clip1][0].attrs["a_min"],a_max=node_map[self.clip1][0].attrs["a_max"])
                new_mul3 = relay.multiply(new_add2, new_clip1)
                new_mul4 = relay.multiply(new_mul3, node_map[self.mul_const2][0])

                weight_concat1 = relay.concatenate([node_map[self.weight_2][0], node_map[self.weight_3][0]], -1)
                channels1 = list(relay.frontend.common.infer_shape(weight_concat1))[-1]
                new_conv2 = relay.nn.conv2d(new_mul2, weight_concat1, strides=conv2.attrs["strides"], padding=conv2.attrs["padding"],
                                                        dilation=conv2.attrs["dilation"], kernel_size=conv2.attrs["kernel_size"],
                                                        data_layout=conv2.attrs["data_layout"], kernel_layout=conv2.attrs["kernel_layout"], is_depthwise=conv2.attrs["is_depthwise"],
                                                        groups=conv2.attrs["groups"], channels=channels1, out_dtype=conv2.attrs["out_dtype"])
                new_add_concat1 = relay.concatenate([relay.reshape(node_map[self.add_const4][0], [1,1,1,1]), relay.reshape(node_map[self.add_const5][0], [1,1,1,1])], -1)
                new_add4 = relay.add(new_conv2, new_add_concat1)
                new_sigmoid1 = relay.sigmoid(new_add4)
                add_shape1 = list(relay.frontend.common.infer_shape(new_sigmoid1))
                slice_shape1 = list(relay.frontend.common.infer_shape(node_map[self.weight_2][0]))[-1]
                out1 = relay.strided_slice(new_sigmoid1, [0,0,0,0], [add_shape1[0], add_shape1[1], add_shape1[2], slice_shape1])
                slice_shape2 = list(relay.frontend.common.infer_shape(node_map[self.weight_3][0]))[-1]
                out4 = relay.strided_slice(new_sigmoid1, [0,0,0,slice_shape1], [add_shape1[0], add_shape1[1], add_shape1[2], slice_shape1 + slice_shape2])

                weight_concat2 = relay.concatenate([node_map[self.weight_4][0], node_map[self.weight_5][0]], -1)
                channels2 = list(relay.frontend.common.infer_shape(weight_concat2))[-1]
                new_conv3 = relay.nn.conv2d(new_mul2, weight_concat2, strides=conv4.attrs["strides"], padding=conv4.attrs["padding"],
                                                        dilation=conv4.attrs["dilation"], kernel_size=conv4.attrs["kernel_size"],
                                                        data_layout=conv4.attrs["data_layout"], kernel_layout=conv4.attrs["kernel_layout"], is_depthwise=conv4.attrs["is_depthwise"],
                                                        groups=conv4.attrs["groups"], channels=channels2, out_dtype=conv4.attrs["out_dtype"])
                new_add_concat2 = relay.concatenate([node_map[self.add_const6][0], node_map[self.add_const7][0]], -1)
                new_add5 = relay.add(new_conv3, new_add_concat2)
                add_shape2 = list(relay.frontend.common.infer_shape(new_add5))
                slice_shape3 = list(relay.frontend.common.infer_shape(node_map[self.weight_4][0]))[-1]
                out0 = relay.strided_slice(new_add5, [0,0,0,0], [add_shape2[0], add_shape2[1], add_shape2[2], slice_shape3])
                slice_shape4 = list(relay.frontend.common.infer_shape(node_map[self.weight_5][0]))[-1]
                out3 = relay.strided_slice(new_add5, [0,0,0,slice_shape3], [add_shape2[0], add_shape2[1], add_shape2[2], slice_shape3 + slice_shape4])


                new_conv4 = relay.nn.conv2d(new_mul4, node_map[self.weight_6][0], strides=conv6.attrs["strides"], padding=conv6.attrs["padding"],
                                                        dilation=conv6.attrs["dilation"], kernel_size=conv6.attrs["kernel_size"],
                                                        data_layout=conv6.attrs["data_layout"], kernel_layout=conv6.attrs["kernel_layout"], is_depthwise=conv6.attrs["is_depthwise"],
                                                        groups=conv6.attrs["groups"], channels=conv6.attrs["channels"], out_dtype=conv6.attrs["out_dtype"])
                new_add6 = relay.add(new_conv4, node_map[self.add_const8][0])
                new_sigmoid2 = relay.sigmoid(new_add6)

                new_tuple=[out0, out1, new_sigmoid2, out3, out4]
                new_concatenate = relay.concatenate(new_tuple, axis=node_map[self.concat][0].attrs['axis'])
                new_cast = relay.cast(new_concatenate, 'float16')

                return new_cast

        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)
        return yolov6t_concat_conv().rewrite(func)


