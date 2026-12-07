# EE6760_Group_J_and_J_Project

Please perform the following steps to use this code:
1) Download Matlab and the Deep Learning toolbox so that convolutional neural networks can be used.
   https://www.mathworks.com/products/deep-learning.html
3) Download the CardRF dataset.
   https://ieee-dataport.org/documents/cardinal-rf-cardrf-outdoor-uavuasdrone-rf-signals-bluetooth-and-wifi-signals-dataset
4) Download the matlab functions from this repository and make sure the CardRF data files are organized at least one directory folder level below or more.
5) Open "RunFile.m" and click run to prepare the CardRF files for CNN training. If the files are already prepared, "prepareCardRFData.m" will be skipped. and the drone identification CNN and the multi-signal classification CNN will be trained. The white gaussian noise will be trialled from -20 dB to 50 dB and a clean run will also be performed.
6) To check for sensitivity, one example is already prepared. Open "runWifiSubset.m" and run it. It will run only wifi router signal files and see how many samples are misclassified at a given Target SNR of your choosing.
