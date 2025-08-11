/* The copyright in this software is being made available under the BSD
 * License, included below. This software may be subject to other third party
 * and contributor rights, including patent rights, and no such rights are
 * granted under this license.
 *
 * Copyright (c) 2010-2022, ITU/ISO/IEC
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 *  * Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 *  * Redistributions in binary form must reproduce the above copyright notice,
 *    this list of conditions and the following disclaimer in the documentation
 *    and/or other materials provided with the distribution.
 *  * Neither the name of the ITU/ISO/IEC nor the names of its contributors may
 *    be used to endorse or promote products derived from this software without
 *    specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS
 * BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF
 * THE POSSIBILITY OF SUCH DAMAGE.
 */

#define DEBUG_VALUES        1 // show values
#define DEBUG_MODEL         1 // show pb with model
#define DEBUG_PRINT         1 // print model info
#define DEBUG_SIMD          1 // tell about non simd version

#include <sadl/model.h>
#include <cmath>
#include <fstream>
#include <chrono>
#include "helper.h"

using namespace std;

#define BIG_MODEL 1
namespace
{

template<typename T_out, typename T_in> 
void load_file(const std::string& fn, sadl::Tensor<T_out> &output)
{
  FILE *fid = fopen(fn.c_str(), "rb");
  for (auto it=output.begin(); it != output.end(); ++it)
  {
    T_in tmp;
    fread(&tmp, sizeof(T_in), 1, fid);
    *it = (T_out)tmp;
  }
}

template<typename T_out, typename T_in> 
void store_file(const std::string& fn, sadl::Tensor<T_in> &input)
{
  FILE *fid = fopen(fn.c_str(), "wb");
  for (auto it=input.begin(); it != input.end(); ++it)
  {
    T_out tmp = (T_out)*it;
    fwrite(&tmp, sizeof(T_out), 1, fid);
  }
}

template<typename T>
void permute_tensor(const sadl::Tensor<T> &input, sadl::Tensor<T> &output)
{
  sadl::Dimensions dim = input.dims();
  sadl::Dimensions dim_new;
  dim_new.resize(dim.size());

  dim_new[0] = dim[0];
  dim_new[1] = dim[3];
  dim_new[2] = dim[1];
  dim_new[3] = dim[2];
  output.resize(dim_new);
  for (int B = 0; B < dim[0]; ++B)
  {
    for (int H = 0; H < dim[1]; ++H)
    {
      for (int W = 0; W < dim[2]; ++W)
      {
        for (int C = 0; C < dim[3]; ++C)
        {
          output(B, C, H, W) = input(B, H, W, C);
        }
      }
    }
  }
}

template<typename T>
void concat_tensor_dim1(const sadl::Tensor<T> &input0, const sadl::Tensor<T> &input1, sadl::Tensor<T> &output)
{
  sadl::Dimensions dim0 = input0.dims();
  sadl::Dimensions dim1 = input1.dims();
  sadl::Dimensions dim_out;
  dim_out.resize(dim0.size());

  dim_out[0] = dim0[0];
  dim_out[1] = dim0[1] + dim1[1];
  dim_out[2] = dim0[2];
  dim_out[3] = dim0[3];
  output.resize(dim_out);
  for (int B = 0; B < dim0[0]; ++B)
  {
    for (int H = 0; H < dim0[2]; ++H)
    {
      for (int W = 0; W < dim0[3]; ++W)
      {
        for (int C = 0; C < dim0[1]; ++C)
        {
          output(B, C, H, W) = input0(B, C, H, W);
        }
        for (int C = 0; C < dim1[1]; ++C)
        {
          output(B, dim0[1] + C, H, W) = input1(B, C, H, W);
        }
      }
    }
  }
}


template<typename T> void infer(const string &filename)
{
  sadl::Model<T> model;
  ifstream       file(filename, ios::binary);
  cout << "[INFO] Model loading" << endl;
  if (!model.load(file))
  {
    cerr << "[ERROR] Unable to read model " << filename << endl;
    exit(-1);
  }

  //  sadl::Tensor<T>::skip_border = true;
  vector<sadl::Tensor<T>> inputs = model.getInputsTemplate();

#if BIG_MODEL
  load_file<T, int>("/home/k00439766/SADL/resi_Y.bin", inputs[0]);
  load_file<T, int>("/home/k00439766/SADL/zhat_Y.bin", inputs[1]);
  load_file<T, int>("/home/k00439766/SADL/resi_UV.bin", inputs[2]);
  load_file<T, int>("/home/k00439766/SADL/zhat_UV.bin", inputs[3]);
#else
  load_file<T, float>("/home/k00439766/SADL/zhat_UV.dat", inputs[0]); //3]);
#endif
  /*
  auto dims = inputs[0].dims();
  for (int n = 0; n < dims[0]; ++n)
  {
    for (int c = 0; c < dims[1]; ++c)
    {
      for (int h = 0; h < dims[2]; ++h)
      {
        for (int w = 0; w < dims[3]; ++w)
          inputs[0](n,c,h,w) = n*1000 + c*100 + h*10 + w;
      }
    }
  }
  */
  cout << "[INFO] Model initilization" << endl;

  if (!model.init(inputs))
  {
    cerr << "[ERROR] issue during initialization" << endl;
    exit(-1);
  }

  if (!model.apply(inputs))
  {
    cerr << "[ERROR] issue during inference" << endl;
    exit(-1);
  }

  if (sadl::Tensor<T>::skip_border)
    cout << "[INFO] discard border size=" << model.result().border_skip << endl;

  const int N = model.getIdsOutput().size();
  sadl::Tensor<T>   t;
  t.resize(model.result(0).dims());

#if BIG_MODEL
#if 0
  load_file<T, int>("/home/k00439766/SADL/rec_Y.dat", t);
  auto it0 = t.begin();
  auto it1 = model.result(0).begin();
  for (; (it0 != t.end()) && (it1 != model.result(0).end()); ++it0, ++it1)
  {
    if (fabs(*it0 - *it1) > 1E-4)
      printf("rec_Y has incorrect values: %f and %f\n", *it0, *it1);
  }
  t.resize(model.result(1).dims());
  load_file<T, int>("/home/k00439766/SADL/rec_UV.bin", t);
  it0 = t.begin();
  it1 = model.result(1).begin();
  for (; (it0 != t.end()) && (it1 != model.result(1).end()); ++it0, ++it1)
  {
    if (*it0 != *it1)
      printf("rec_UV has incorrect values: %d and %d\n", *it0, *it1);
  }  
#else
  sadl::Tensor<T> rec_Y_t, rec_UV_t, rec_tranc;
  permute_tensor<T>(model.result(0), rec_Y_t);
  permute_tensor<T>(model.result(1), rec_UV_t);
  concat_tensor_dim1<T>(rec_Y_t, rec_UV_t, rec_tranc);
  store_file<unsigned char, T>("rec_1024x1024_8bit_444.yuv", rec_tranc);
#endif  
#else
  load_file<T>("/home/k00439766/SADL/psi_UV.dat", t);
  auto it0 = t.begin();
  auto it1 = model.result(0).begin();
  for (; (it0 != t.end()) && (it1 != model.result(0).end()); ++it0, ++it1)
  {
    if (fabs(*it0 - *it1) > 1E-4)
      printf("rec_Y has incorrect values: %f and %f\n", *it0, *it1);
  }
  t.resize(model.result(1).dims());
#endif  
  //for (int i = 0; i < N; ++i)
  //  cout << "[INFO] output " << i << '\n' << model.result(i) << endl;
}

}   // namespace

int main(int argc, char **argv)
{
  if (argc != 2)
  {
    cout << "[ERROR] sample filename_model" << endl;
    return 1;
  }

  const string filename_model = argv[1];

  sadl::layers::TensorInternalType::Type type_model = getModelType(filename_model);
  switch (type_model)
  {
  case sadl::layers::TensorInternalType::Float: infer<float>(filename_model); break;
  case sadl::layers::TensorInternalType::Int32: infer<int32_t>(filename_model); break;
  case sadl::layers::TensorInternalType::Int16: infer<int16_t>(filename_model); break;
  default: cerr << "[ERROR] unsupported type" << endl; exit(-1);
  }

  return 0;
}
