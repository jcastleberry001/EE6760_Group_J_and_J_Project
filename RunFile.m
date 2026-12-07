data = prepareCardRFData('datapath', 'processedCardRF.mat');
snrValues = [-20:10:50, Inf];
numRuns   = numel(snrValues);

%Preallocate arrays to record metrics
snrLabels    = strings(numRuns, 1);
binAcc       = zeros(numRuns, 1);
binCI_Low    = zeros(numRuns, 1);
binCI_High   = zeros(numRuns, 1);

multiAcc     = zeros(numRuns, 1);
multiCI_Low  = zeros(numRuns, 1);
multiCI_High = zeros(numRuns, 1);

%Run sweep
for k = 1:numRuns
    currentSNR = snrValues(k);

    if isinf(currentSNR)
        snrTag = "Clean";
        snrLabels(k) = "Clean (No AWGN)";
    else
        snrTag = sprintf("%ddB", currentSNR);
        snrLabels(k) = sprintf("%d dB", currentSNR);
    end

    fprintf('Running Sweep Step %d/%d — Target SNR: %s\n', k, numRuns, snrLabels(k));

    %Train & evaluate Binary CNN
    [~, accB, resB] = trainBinaryCNN(data, ...
        TargetSNR = currentSNR, ...
        SaveModelPath = sprintf("netBinary_%s.mat", snrTag), ShowPlot = false); 

    binAcc(k)     = accB * 100;
    binCI_Low(k)  = resB.ci95(1) * 100;
    binCI_High(k) = resB.ci95(2) * 100;

    %Train & evaluate Multi-Class CNN
    [~, accM, resM] = trainMultiClassCNN(data, TargetSNR = currentSNR, SaveModelPath = sprintf("netMulti_%s.mat", snrTag), ShowPlot = false);
    multiAcc(k)     = accM * 100;
    multiCI_Low(k)  = resM.ci95(1) * 100;
    multiCI_High(k) = resM.ci95(2) * 100;
end

%Display consolidated results table with 95% confidence bounds
sweepSummary = table(snrLabels, binAcc, binCI_Low, binCI_High, multiAcc, multiCI_Low, multiCI_High, ...
    'VariableNames', {'SNR', 'BinaryAcc_Pct', 'Bin_CI95_Low', 'Bin_CI95_High', ...
                      'MultiAcc_Pct', 'Multi_CI95_Low', 'Multi_CI95_High'});
disp(sweepSummary);
save('snrSweepSummary.mat', 'sweepSummary');
