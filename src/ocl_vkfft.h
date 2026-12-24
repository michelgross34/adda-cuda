#ifndef ADDA_OCL_VKFFT_H
#define ADDA_OCL_VKFFT_H

#include "oclcore.h"

typedef struct AddaVkFFTPlan AddaVkFFTPlan;

AddaVkFFTPlan *adda_vkfft_create(size_t length,size_t batches,cl_mem *buffer);
void adda_vkfft_execute(AddaVkFFTPlan *plan,cl_mem *buffer,bool inverse);
void adda_vkfft_destroy(AddaVkFFTPlan *plan);

#endif
