#include <gtest/gtest.h>

#include "tensor.h"
#include "shape.h"
#include "operators.h"

TEST(MxDRFTest, InterfaceExample)
{
	Tensor *tensor;
	ASSERT_EQ(MXS_OK, tensor_ctor(&tensor, MXDTYPE_FLOAT32,
			      (struct TensorShape){.shape={2, 2, 0}}));


	mx_float32_t *data = (mx_float32_t *)tensor->data;
	size_t ct = 0;
	for (size_t i = 0; i < 2; i++) {
		for (size_t j = 0; j < 2; j++) {
			data[i * 2 + j] = ct++;
		}
	}

	ASSERT_EQ(MXS_OK, tensor_require_grad(tensor));
	ASSERT_EQ(MXS_OK, tensor_zero_grad(tensor));
	tensor_print(tensor, stdout);

	tensor_dtor(tensor);
}

TEST(MxDRFTest, TensorAdds)
{
	Tensor *tensor1 = NULL, *tensor2 = NULL;
	ASSERT_EQ(MXS_OK, tensor_ctor(&tensor1, MXDTYPE_FLOAT32,
			      (struct TensorShape){.shape={2, 2, 0}}));
	ASSERT_EQ(MXS_OK, tensor_ctor(&tensor2, MXDTYPE_FLOAT32,
			      (struct TensorShape){.shape={0}}));


	mx_float32_t *data1 = (mx_float32_t *)tensor1->data;
	mx_float32_t *data2 = (mx_float32_t *)tensor2->data;
	size_t ct = 0;
	for (size_t i = 0; i < 2; i++) {
		for (size_t j = 0; j < 2; j++) {
			data1[i * 2 + j] = ct++;
		}
	}
	*data2 = 12.;
	// for (size_t i = 0; i < 2; i++) {
	// 	for (size_t j = 0; j < 2; j++) {
	// 		data2[i * 2 + j] = ct++;
	// 	}
	// }

	ASSERT_EQ(MXS_OK, tensor_require_grad(tensor1));
	ASSERT_EQ(MXS_OK, tensor_zero_grad(tensor1));
	tensor_print(tensor1, stdout);

	ASSERT_EQ(MXS_OK, tensor_require_grad(tensor2));
	ASSERT_EQ(MXS_OK, tensor_zero_grad(tensor2));
	tensor_print(tensor2, stdout);

	Tensor *tensor_res = NULL;
	ASSERT_EQ(MXS_OK, tensor_add_operator(&tensor_res, tensor1, tensor2));
	tensor_print(tensor_res, stdout);

	Tensor *tensor_nres = NULL;
	ASSERT_EQ(MXS_OK, tensor_mul_operator(&tensor_nres, tensor_res, tensor1));
	tensor_print(tensor_nres, stdout);

	tensor_backward(tensor_nres);

	tensor_print(tensor1, stdout);
	tensor_print(tensor2, stdout);
	tensor_print(tensor_res, stdout);
	tensor_print(tensor_nres, stdout);

	tensor_dtor(tensor1);
	tensor_dtor(tensor2);
	tensor_dtor(tensor_res);
	tensor_dtor(tensor_nres);
}
