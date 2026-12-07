function [netMulti, accuracyMulti, results] = trainMultiClassCNN(dataInput, opts)
    arguments
        dataInput = 'processedCardRF.mat'
        opts.TargetSNR (1,1) double = Inf         
        opts.ApplyAWGNToVal (1,1) logical = true
        opts.MaxEpochs (1,1) double = 15
        opts.InitialLearnRate (1,1) double = 1e-5
        opts.MiniBatchSize (1,1) double = 64
        opts.SaveModelPath (1,1) string = "netMultiClass.mat"
        opts.ShowPlot (1,1) logical = true
        opts.TrainDronesOnly (1,1) logical = false
    end

    % Accept either a file path or an already-loaded struct
    if ischar(dataInput) || isstring(dataInput)
        loaded = load(dataInput, 'dataStruct');
        dataStruct = loaded.dataStruct;
    else
        dataStruct = dataInput;
    end

    XData = dataStruct.XData;
    signalLength = dataStruct.signalLength;

    if isfield(dataStruct, 'Labels')
        Labels = dataStruct.Labels;
    else
        Labels = categorical(dataStruct.rawLabels);
    end

    % Reuse the exact shared partition so Stage 1 and Stage 2 share validation samples
    if isfield(dataStruct, 'cvp')
        cvp = dataStruct.cvp;
    else
        warning('dataStruct.cvp not found; generating a new stratified partition.');
        cvp = cvpartition(Labels, 'HoldOut', 0.2, 'Stratify', true);
    end

    trainIdx = training(cvp);
    valIdx   = test(cvp);

    % Optional: Restrict Stage 2 training/validation strictly to Drone classes
    % while preserving the exact global train/val boundary
    if opts.TrainDronesOnly
        DroneLabels = { ...
            '3DR_IRIS_UAV_CONTROLLER', 'BEEBEERUN_UAV_CONTROLLER', 'BEEBEERUN_UAV_FLYING', ...
            'DJI_INSPIRE_UAV_CONTROLLER', 'DJI_INSPIRE_UAV_FLYING', 'DJI_INSPIRE_UAV_FLYING_NLOS', ...
            'DJI_INSPIRE_UAV_VIDEOING', 'DJI_M600_UAV_CONTROLLER', 'DJI_M600_UAV_FLYING', ...
            'DJI_M600_UAV_FLYING_NLOS', 'DJI_MAVICPRO_UAV_CONTROLLER', 'DJI_MAVICPRO_UAV_FLYING', ...
            'DJI_MAVICPRO_UAV_HOVERING', 'DJI_PHANTOM_UAV_CONTROLLER', 'DJI_PHANTOM_UAV_FLYING_NLOS', ...
            'DJI_PHANTOM_UAV_HOVERING'};
        isDrone = ismember(string(Labels), DroneLabels);
        trainIdx = trainIdx & isDrone;
        valIdx   = valIdx & isDrone;
        Labels   = removecats(Labels);
    end

    classNames = categories(Labels);
    numClasses = numel(classNames);

    XTrain = XData(:, :, :, trainIdx);
    YTrain = Labels(trainIdx);
    XVal   = XData(:, :, :, valIdx);
    YVal   = Labels(valIdx);

    XTrain = addAWGN(XTrain, opts.TargetSNR, 42);
    if opts.ApplyAWGNToVal
        XVal = addAWGN(XVal, opts.TargetSNR, 99);
    end

    % Specific Signal Classification Architecture
    layers = [
        imageInputLayer([signalLength, 1, 2], "Name", "input")

        convolution2dLayer([31, 1], 32, "Padding", "same", "Name", "conv_1")
        batchNormalizationLayer("Name", "bn_1")
        reluLayer("Name", "relu_1")
        maxPooling2dLayer([2, 1], "Stride", [2, 1], "Name", "pool_1")

        convolution2dLayer([15, 1], 64, "Padding", "same", "Name", "conv_2")
        batchNormalizationLayer("Name", "bn_2")
        reluLayer("Name", "relu_2")
        maxPooling2dLayer([2, 1], "Stride", [2, 1], "Name", "pool_2")

        convolution2dLayer([7, 1], 128, "Padding", "same", "Name", "conv_3")
        batchNormalizationLayer("Name", "bn_3")
        reluLayer("Name", "relu_3")

        fullyConnectedLayer(numClasses, "Name", "fc")
        softmaxLayer("Name", "softmax")
        classificationLayer("Name", "output")];

    plotMode = "none";
    if opts.ShowPlot
        plotMode = "training-progress";
    end

    options = trainingOptions("adam", ...
        "InitialLearnRate", opts.InitialLearnRate, ...
        "MaxEpochs", opts.MaxEpochs, ...
        "MiniBatchSize", opts.MiniBatchSize, ...
        "ValidationData", {XVal, YVal}, ...
        "ValidationFrequency", 30, ...
        "Shuffle", "every-epoch", ...
        "Plot", plotMode, ...
        "Verbose", true);

    fprintf('Starting Stage 2: Multi-Class CNN Training (%d classes)...\n', numClasses);
    netMulti = trainNetwork(XTrain, YTrain, layers, options);

    [accuracyMulti, ci95Multi, perClassCI, sampleTable] = evaluateMultiClassConfidence(netMulti, XVal, YVal, 0.75);
    YPred = sampleTable.PredictedLabel;

    if isinf(opts.TargetSNR) || isnan(opts.TargetSNR)
        snrText = 'Clean (No AWGN)';
    else
        snrText = sprintf('SNR = %g dB', opts.TargetSNR);
    end

    figure;
    cm = confusionchart(YVal, YPred);
    cm.Title = sprintf('Multi-Class Classification (%s) | Acc: %.2f%% [%.2f%%, %.2f%%]', ...
        snrText, accuracyMulti * 100, ci95Multi(1) * 100, ci95Multi(2) * 100);
    cm.RowSummary = 'row-normalized';
    cm.ColumnSummary = 'column-normalized';

    results.YVal = YVal;
    results.YPred = YPred;
    results.valIdx = valIdx;
    results.classNames = classNames;
    results.accuracy = accuracyMulti;     
    results.ci95 = ci95Multi;             
    results.perClassCI = perClassCI;      
    results.sampleTable = sampleTable;

    if opts.SaveModelPath ~= ""
        save(opts.SaveModelPath, 'netMulti', 'accuracyMulti', 'results');
    end
end