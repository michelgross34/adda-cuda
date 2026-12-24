#include "const.h"
#include "ocl_vkfft.h"

#define VKFFT_BACKEND 3
#include <vkFFT.h>

struct AddaVkFFTPlan {
	VkFFTApplication application;
	cl_context context;
	cl_device_id device;
	pfUINT buffer_bytes;
	size_t scratch_bytes;
};

static void check_vkfft(VkFFTResult status,const char *operation)
{
	if (status!=VKFFT_SUCCESS) LogError(ONE_POS,"VkFFT %s failed (code %d)",operation,(int)status);
}

AddaVkFFTPlan *adda_vkfft_create(size_t length,size_t batches,cl_mem *buffer)
{
	AddaVkFFTPlan *plan=calloc(1,sizeof(*plan));
	if (!plan) LogError(ONE_POS,"Cannot allocate VkFFT plan");
	plan->context=context;
	CL_CH_ERR(clGetCommandQueueInfo(command_queue,CL_QUEUE_DEVICE,sizeof(plan->device),&plan->device,NULL));
	size_t bytes;
	CL_CH_ERR(clGetMemObjectInfo(*buffer,CL_MEM_SIZE,sizeof(bytes),&bytes,NULL));
	if (!length || !batches || bytes/(2*sizeof(double))/length<batches)
		LogError(ONE_POS,"VkFFT buffer too small for %zu batches of length %zu",batches,length);
	plan->buffer_bytes=bytes;
	VkFFTConfiguration config=VKFFT_ZERO_INIT;
	config.FFTdim=1;
	config.size[0]=length;
	config.numberBatches=batches;
	config.doublePrecision=1;
	config.normalize=0; // ADDA accounts for the inverse scale in the Green tensor.
	config.device=&plan->device;
	config.context=&plan->context;
	config.bufferSize=&plan->buffer_bytes;
	config.buffer=buffer;
	check_vkfft(initializeVkFFT(&plan->application,config),"initialization");
	if (plan->application.configuration.tempBuffer && plan->application.configuration.tempBuffer[0]) {
		CL_CH_ERR(clGetMemObjectInfo(plan->application.configuration.tempBuffer[0],CL_MEM_SIZE,
			sizeof(plan->scratch_bytes),&plan->scratch_bytes,NULL));
		oclMem+=plan->scratch_bytes;
		if (oclMemPeak<oclMem) oclMemPeak=oclMem;
		if (oclMemMaxObj<plan->scratch_bytes) oclMemMaxObj=plan->scratch_bytes;
	}
	return plan;
}

void adda_vkfft_execute(AddaVkFFTPlan *plan,cl_mem *buffer,bool inverse)
{
	VkFFTLaunchParams params=VKFFT_ZERO_INIT;
	params.commandQueue=&command_queue;
	params.buffer=buffer;
	check_vkfft(VkFFTAppend(&plan->application,inverse ? 1 : -1,&params),"execution");
}

void adda_vkfft_destroy(AddaVkFFTPlan *plan)
{
	if (!plan) return;
	deleteVkFFT(&plan->application);
	oclMem-=plan->scratch_bytes;
	free(plan);
}
