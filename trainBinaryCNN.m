function [netBinary, accuracyBin, results] = trainBinaryCNN(dataInput, opts)
    arguments
        dataInput = 'processedCardRF.mat'
        opts.TargetSNR (1,1) double = Inf          
        opts.ApplyAWGNToVal (1,1) logical = true 
        opts.MaxEpochs (1,1) double = 10
        opts.InitialLearnRate (1,1) double = 1e-5
        opts.MiniBatchSize (1,1) double = 64
        opts.SaveModelPath (1,1) string = "netBinary.mat"
        opts.ShowPlot (1,1) logical = true
    end

    % Accept either a file path or an already-loaded struct
    if ischar(dataInput) || isstring(dataInput)
        loaded = load(dataInput, 'dataStruct');
        dataStruct = loaded.dataStruct;
    else
        dataStruct = dataInput;
    end

    XData = dataStruct.XData;
    rawLabels = dataStruct.rawLabels;
    signalLength = dataStruct.signalLength;

    DroneLabels = { ...
        '3DR_IRIS_UAV_CONTROLLER', 'BEEBEERUN_UAV_CONTROLLER', 'BEEBEERUN_UAV_FLYING', ...
        'DJI_INSPIRE_UAV_CONTROLLER', 'DJI_INSPIRE_UAV_FLYING', 'DJI_INSPIRE_UAV_FLYING_NLOS', ...
        'DJI_INSPIRE_UAV_VIDEOING', 'DJI_M600_UAV_CONTROLLER', 'DJI_M600_UAV_FLYING', ...
        'DJI_M600_UAV_FLYING_NLOS', 'DJI_MAVICPRO_UAV_CONTROLLER', 'DJI_MAVICPRO_UAV_FLYING', ...
        'DJI_MAVICPRO_UAV_HOVERING', 'DJI_PHANTOM_UAV_CONTROLLER', 'DJI_PHANTOM_UAV_FLYING_NLOS', ...
        'DJI_PHANTOM_UAV_HOVERING'};

    isDrone = ismember(rawLabels, DroneLabels);
    BinaryLabelsCat = categorical(isDrone, [true, false], {'Drone', 'Not_Drone'});

    cvpBin = cvpartition(BinaryLabelsCat, 'HoldOut', 0.2, 'Stratify', true);
    XTrainBin = XData(:, :, :, training(cvpBin));
    YTrainBin = BinaryLabelsCat(training(cvpBin));
    XValBin   = XData(:, :, :, test(cvpBin));
    YValBin   = BinaryLabelsCat(test(cvpBin));

    XTrainBin = addAWGN(XTrainBin, opts.TargetSNR, 42);
    if opts.ApplyAWGNToVal
        XValBin = addAWGN(XValBin, opts.TargetSNR, 99);
    end

    binaryLayers = [
        imageInputLayer([signalLength, 1, 2], "Name", "input")

        convolution2dLayer([31, 1], 32, "Padding", "same", "Name", "bin_conv_1")
        batchNormalizationLayer("Name", "bin_bn_1")
        reluLayer("Name", "bin_relu_1")
        maxPooling2dLayer([2, 1], "Stride", [2, 1], "Name", "bin_pool_1")

        convolution2dLayer([15, 1], 64, "Padding", "same", "Name", "bin_conv_2")
        batchNormalizationLayer("Name", "bin_bn_2")
        reluLayer("Name", "bin_relu_2")
        maxPooling2dLayer([2, 1], "Stride", [2, 1], "Name", "bin_pool_2")

        convolution2dLayer([7, 1], 128, "Padding", "same", "Name", "bin_conv_3")
        batchNormalizationLayer("Name", "bin_bn_3")
        reluLayer("Name", "bin_relu_3")

        fullyConnectedLayer(2, "Name", "fc_bin")
        softmaxLayer("Name", "softmax_bin")
        classificationLayer("Name", "output_bin")];

    plotMode = "none";
    if opts.ShowPlot
        plotMode = "training-progress";
    end

    optionsBin = trainingOptions("adam", ...
        "InitialLearnRate", opts.InitialLearnRate, ...
        "MaxEpochs", opts.MaxEpochs, ...
        "MiniBatchSize", opts.MiniBatchSize, ...
        "ValidationData", {XValBin, YValBin}, ...
        "ValidationFrequency", 30, ...
        "Shuffle", "every-epoch", ...
        "Plot", plotMode, ...
        "Verbose", true);

    fprintf('Starting Stage 1: Binary Drone Detection Training...\n');
    netBinary = trainNetwork(XTrainBin, YTrainBin, binaryLayers, optionsBin);

    [accuracyBin, ci95Bin, sampleBoundsBin] = computeConfidenceBounds(netBinary, XValBin, YValBin, 0.80);
    YPredBin = sampleBoundsBin.PredictedLabel;

    if isinf(opts.TargetSNR) || isnan(opts.TargetSNR)
        snrText = 'Clean (No AWGN)';
    else
        snrText = sprintf('SNR = %g dB', opts.TargetSNR);
    end

    figure;
    cm = confusionchart(YValBin, YPredBin);
    cm.Title = sprintf('Binary Drone Classification (%s) | Acc: %.2f%% [%.2f%%, %.2f%%]', ...
        snrText, accuracyBin * 100, ci95Bin(1) * 100, ci95Bin(2) * 100);
    cm.RowSummary = 'row-normalized';
    cm.ColumnSummary = 'column-normalized';

    results.YVal = YValBin;
    results.YPred = YPredBin;
    results.cvp = cvpBin;
    results.accuracy = accuracyBin;       
    results.ci95 = ci95Bin;              
    results.sampleBounds = sampleBoundsBin;

    if opts.SaveModelPath ~= ""
        save(opts.SaveModelPath, 'netBinary', 'accuracyBin', 'results');
    end
end