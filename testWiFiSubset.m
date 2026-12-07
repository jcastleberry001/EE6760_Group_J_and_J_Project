function wifiResults = testWiFiSubset(dataInput, netBinary, netMulti, opts)
    arguments
        dataInput = 'processedCardRF.mat'
        netBinary = []
        netMulti  = []
        opts.TargetSNR (1,1) double = Inf
        opts.WiFiPattern (1,1) string = "WIFI" % Matches e.g. 'WIFI_ROUTER', 'NETGEAR_WIFI', etc.
        opts.UseValSplitOnly (1,1) logical = true
    end

    % Load dataStruct if a path was passed
    if ischar(dataInput) || isstring(dataInput)
        loaded = load(dataInput, 'dataStruct');
        dataStruct = loaded.dataStruct;
    else
        dataStruct = dataInput;
    end

    rawLabelsStr = string(dataStruct.rawLabels);

    % 1. Find all samples matching the Wi-Fi router label pattern
    isWiFi = contains(upper(rawLabelsStr), upper(opts.WiFiPattern));

    % Restrict to the held-out validation split so training bursts aren't tested
    if opts.UseValSplitOnly && isfield(dataStruct, 'cvp')
        targetMask = isWiFi & test(dataStruct.cvp);
    else
        targetMask = isWiFi;
    end

    if ~any(targetMask)
        error('No samples matched pattern "%s". Available labels: %s', ...
            opts.WiFiPattern, strjoin(unique(rawLabelsStr), ', '));
    end

    XWiFi = dataStruct.XData(:, :, :, targetMask);
    YWiFiMulti = categorical(rawLabelsStr(targetMask));
    numWiFi = size(XWiFi, 4);

    % Apply AWGN if evaluating at a specific SNR
    XWiFi = addAWGN(XWiFi, opts.TargetSNR, 99);

    fprintf('\n=== Isolated Wi-Fi Router Evaluation (%d validation samples) ===\n', numWiFi);
    fprintf('Matched Wi-Fi Classes: %s\n', strjoin(string(categories(YWiFiMulti)), ', '));

    % 2. Test Stage 1 (Binary CNN): Should classify Wi-Fi routers as 'Not_Drone'
    if ~isempty(netBinary)
        YWiFiBin = categorical(repmat("Not_Drone", numWiFi, 1), {'Drone', 'Not_Drone'});
        [accBin, ci95Bin, binTable] = computeConfidenceBounds(netBinary, XWiFi, YWiFiBin, 0.80);

        falseDroneRate = mean(binTable.PredictedLabel == 'Drone') * 100;
        fprintf('Stage 1 (Binary) Correct Rejection ("Not_Drone"): %.2f%% (95%% CI: [%.2f%%, %.2f%%])\n', ...
            accBin * 100, ci95Bin(1) * 100, ci95Bin(2) * 100);
        fprintf('Stage 1 False Drone Alarm Rate on Wi-Fi: %.2f%%\n', falseDroneRate);

        wifiResults.binaryTable = binTable;
        wifiResults.binaryAcc   = accBin;
        wifiResults.binaryCI95  = ci95Bin;
    end

    % 3. Test Stage 2 (Multi-Class CNN): Specific Wi-Fi router model/class identification
    if ~isempty(netMulti)
        [YPredMulti, scoresMulti] = classify(netMulti, XWiFi);
        correctMulti = (YPredMulti == YWiFiMulti);
        [accMulti, ci95Multi] = binofit(sum(correctMulti), numWiFi, 0.05);

        [maxConf, ~] = max(scoresMulti, [], 2);
        multiTable = table(YWiFiMulti, YPredMulti, maxConf, correctMulti, ...
            'VariableNames', {'TrueWiFiClass', 'PredictedClass', 'Confidence', 'IsCorrect'});

        fprintf('Stage 2 (Multi-Class) Wi-Fi Identification Accuracy: %.2f%% (95%% CI: [%.2f%%, %.2f%%])\n', ...
            accMulti * 100, ci95Multi(1) * 100, ci95Multi(2) * 100);

        % Show what misclassified Wi-Fi signals were mistaken for
        misclassified = multiTable(~multiTable.IsCorrect, :);
        if ~isempty(misclassified)
            fprintf('\nMisclassified Wi-Fi Samples Breakdown:\n');
            summary(misclassified.PredictedClass);
        end

        wifiResults.multiTable = multiTable;
        wifiResults.multiAcc   = accMulti;
        wifiResults.multiCI95  = ci95Multi;
    end
end