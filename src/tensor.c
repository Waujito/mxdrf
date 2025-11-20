#include <assert.h>
#include <string.h>

#include "tensor.h"
#include "internal/mallocator.h"


MXError_t tensor_ctor(struct Tensor **dst, enum MXDtype dtype, struct TensorShape shape) {
	if (!dst) {
		return MXS_FAILURE;
	}

	if (dtype != MXDTYPE_FLOAT32) {
		log_error("Non float32 dtype is not implemented yet!");
		return MXS_FAILURE;
	}

	size_t storage_size = mx_shape_storage_size(&shape);

	storage_size *= sizeof(mx_float32_t);

	void *data = mx_malloc(storage_size);
	if (!data) {
		return MXS_ALLOCATION;
	}

	struct Tensor *tensor = mx_malloc(sizeof(struct Tensor));
	if (!tensor) {
		mx_free(data);
		return MXS_ALLOCATION;
	}
	*tensor = (struct Tensor){0};

	tensor->shape = shape; 
	tensor->dtype = dtype;
	tensor->data = data;
	tensor->grad.requires_grad = 0;

	tensor->linked_ct = 1;

	*dst = tensor;
	return MXS_OK;
}

void tensor_dtor(struct Tensor *tensor) {
	if (!tensor)
		return;

	tensor->linked_ct--;

	if (tensor->linked_ct <= 0) {
		mx_free(tensor->data);

		if (tensor->grad.requires_grad) {
			tensor_dtor(tensor->grad.grad_tensor);
		}

		if (tensor->grad.input_cnt) {
			free(tensor->grad.input_tensors);
		}

		mx_free(tensor);
	}
}

struct partial_print_data {
	enum MXDtype dtype;
	size_t shape_depth;
	size_t *shape;
	FILE *stream;
	void *data;
};
static void print_part(size_t shape_idx, struct partial_print_data *data) {
	assert (data);

	if (shape_idx != data->shape_depth) {
		fprintf(data->stream, "[");
		size_t print_len = data->shape[shape_idx];
		for (size_t i = 0; i < print_len; i++) {
			print_part(shape_idx + 1, data);

			if (i + 1 < print_len) {
				if (shape_idx == 0 && data->shape_depth > 1) {
					fprintf(data->stream, "\n ");
				} else {
					fprintf(data->stream, ", ");
				}
			}
		}
		fprintf(data->stream, "]");

		return;
	}

	fprintf(data->stream, "%f", *(mx_float32_t *)data->data);
	fflush(data->stream);
	data->data += sizeof(mx_float32_t);
}

static void print_shape(struct TensorShape *shape, FILE *stream) {
	size_t shape_depth = mx_shape_depth(shape);
	fprintf(stream, "(");
	for (size_t i = 0; i < shape_depth; i++) {
		fprintf(stream, "%zu", shape->shape[i]);

		if (i + 1 < shape_depth) {
			fprintf(stream, ", ");
		}
	}
	fprintf(stream, ")");
}

void tensor_print(struct Tensor *tensor, FILE *stream) {
	if (!tensor)
		return;

	if (tensor->dtype != MXDTYPE_FLOAT32)
		return;

	struct partial_print_data print_data = {
		.dtype = tensor->dtype,
		.shape_depth = mx_shape_depth(&tensor->shape),
		.shape = tensor->shape.shape,
		.stream = stream,
		.data = tensor->data,
	};

	fprintf(stream, "Tensor (shape=");
	print_shape(&tensor->shape, stream);
	fprintf(stream, ", data=\n");
	print_part(0, &print_data);

	if (tensor->grad.requires_grad) {
		fprintf(stream, ",\ngrad=");
		tensor_print(tensor->grad.grad_tensor, stream);
	}

	fprintf(stream, ")\n");
}

static MXError_t tensor_self_prop_fn(struct TensorGrad *grad) {
	return MXS_OK;
}

static const struct GradFn self_grad = {
	.name = "SelfTensorGrad",
	.prop_fn = tensor_self_prop_fn,
};

MXError_t tensor_require_grad(struct Tensor *tensor) {
	if (!tensor)
		return MXS_FAILURE;

	tensor->grad.input_cnt = 0;
	tensor->grad.input_tensors = NULL;
	tensor->grad.grad_fn = &self_grad;

	tensor->grad.requires_grad = 1;
	tensor->grad.self_tensor = tensor;

	
	MXError_t ret = tensor_ctor(&tensor->grad.grad_tensor, 
			     	tensor->dtype, tensor->shape);
	if (ret) {
		return ret;
	}

	return MXS_OK;
}

MXError_t tensor_fill_zeros(struct Tensor *tensor) {
	if (!tensor)
		return MXS_FAILURE;

	size_t storage_size = mx_shape_storage_size(&tensor->shape);
	storage_size *= sizeof(mx_float32_t);

	memset(tensor->data, 0, storage_size);

	return MXS_OK;
}

MXError_t tensor_fill_ones(struct Tensor *tensor) {
	if (!tensor)
		return MXS_FAILURE;

	size_t storage_size = mx_shape_storage_size(&tensor->shape);

	mx_float32_t *data = tensor->data;
	for (size_t i = 0; i < storage_size; i++) {
		data[i] = 1.;
	}

	return MXS_OK;
}

MXError_t tensor_zero_grad(struct Tensor *tensor) {
	if (!tensor)
		return MXS_FAILURE;

	if (!tensor->grad.requires_grad)
		return MXS_FAILURE;

	return tensor_fill_zeros(tensor->grad.grad_tensor);
}

static MXError_t tensor_backward_recursive(struct Tensor *tensor) {
	assert (tensor);
	if (!tensor->grad.requires_grad)
		return MXS_OK;

	if (tensor->grad.grad_fn) {
		eprintf("backprop %s\n", tensor->grad.grad_fn->name);
		tensor->grad.grad_fn->prop_fn(&tensor->grad);
	}

	for (size_t i = 0; i < tensor->grad.input_cnt; i++) {
		tensor_backward_recursive(tensor->grad.input_tensors[i]);
	}

	return MXS_OK;
}

MXError_t tensor_backward(struct Tensor *tensor) {
	if (!tensor)
		return MXS_FAILURE;

	if (!tensor->grad.requires_grad)
		return MXS_OK;

	// dt/dt
	MXError_t ret = tensor_fill_ones(tensor->grad.grad_tensor);
	if (ret) {
		return ret;
	}

	tensor_backward_recursive(tensor);

	return MXS_OK;
}


