#include <assert.h>

#include "operators.h"
#include "internal/mallocator.h"

static MXError_t tensor_mul_backward(struct TensorGrad *grad) {
	assert (grad);
	assert (grad->input_cnt == 2);


	size_t storage_size = mx_shape_storage_size(&grad->self_tensor->shape);
	mx_float32_t *self_grad = grad->grad_tensor->data;
	mx_float32_t *self_data = grad->self_tensor->data;

	for (size_t i = 0; i < grad->input_cnt; i++) {
		struct Tensor *itensor = grad->input_tensors[i];
		if (!itensor->grad.requires_grad)
			continue;

		mx_float32_t *itensor_grad = itensor->grad.grad_tensor->data;
		mx_float32_t *itensor_data = itensor->data;

		if (mx_shape_depth(&itensor->shape) == 0) {
			*itensor_grad = 0;
			for (size_t j = 0; j < storage_size; j++) {
				*itensor_grad += *itensor_data * self_grad[j] 
				+ *itensor_grad * self_data[j];
			}
		} else {
			for (size_t j = 0; j < storage_size; j++) {
				itensor_grad[j] = itensor_data[j] * self_grad[j] 
				+ itensor_grad[j] * self_data[j];
			}
		}
	}
	return MXS_OK;
}

static const struct GradFn mul_grad = {
	.prop_fn = tensor_mul_backward,
	.name = "MulBackward"
};

MXError_t tensor_mul_operator(struct Tensor **dst, struct Tensor *a, struct Tensor *b) {
	if (!dst || !a || !b) {
		return MXS_FAILURE;
	}

	if (a->dtype != b->dtype) {
		return MXS_DTYPE_MISMATCH;
	}

	if (mx_shape_depth(&a->shape) == 0) {
		struct Tensor *tmp = a;
		a = b;
		b = a;
	}

	if (!mx_are_shapes_equal(&a->shape, &b->shape)
		&& mx_shape_depth(&b->shape) != 0) {
		return MXS_SHAPE_MISMATCH;
	}	

	MXError_t ret = MXS_OK;
	if ((ret = tensor_ctor(dst, a->dtype, a->shape))) {
		return ret;
	}

	size_t storage_el_len = mx_shape_storage_size(&a->shape);

	mx_float32_t *a_data_ptr = a->data;
	mx_float32_t *b_data_ptr = b->data;
	mx_float32_t *dst_data_ptr = (*dst)->data;

	if (mx_shape_depth(&b->shape) == 0) {
		for (size_t i = 0; i < storage_el_len; i++) {
			dst_data_ptr[i] = a_data_ptr[i] * *b_data_ptr;
		}
	} else {
		for (size_t i = 0; i < storage_el_len; i++) {
			dst_data_ptr[i] = a_data_ptr[i] * b_data_ptr[i];
		}
	}

	int use_grad = a->grad.requires_grad || b->grad.requires_grad;

	if (!use_grad)
		return MXS_OK;

	ret = tensor_require_grad(*dst);
	if (ret) {
		return ret;
	}
	tensor_zero_grad(*dst);

	(*dst)->grad.self_tensor = (*dst);
	(*dst)->grad.input_cnt = 2;
	(*dst)->grad.input_tensors = mx_malloc(2 * sizeof(struct Tensor *));
	(*dst)->grad.input_tensors[0] = a;
	(*dst)->grad.input_tensors[1] = b;
	(*dst)->grad.grad_fn = &mul_grad;

	return MXS_OK;
}
