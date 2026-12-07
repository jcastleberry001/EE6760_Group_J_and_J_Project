load('netBinary_50dB.mat', 'netBinary');
load('netMulti_50dB.mat', 'netMulti');

% Test only Wi-Fi router validation samples
wifiRes = testWiFiSubset('processedCardRF.mat', netBinary, netMulti, TargetSNR=50);

% Inspect individual Wi-Fi predictions and confidence scores
disp(wifiRes.multiTable);