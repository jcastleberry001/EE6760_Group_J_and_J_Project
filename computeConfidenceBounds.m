function [accMean, ci95, perSampleTable] = computeConfidenceBounds(net, XVal, YVal, confThreshold)
    if nargin < 4
        confThreshold = 0.75; % Default rejection threshold for low-confidence detections
    end

    [YPred, scores] = classify(net, XVal);
    [maxConf, ~] = max(scores, [], 2);
    sortedScores = sort(scores, 2, 'descend');
    margin = sortedScores(:, 1) - sortedScores(:, 2);

    %95% Bootstrap Confidence Interval on Overall Accuracy
    correctVec = double(YPred == YVal);
    accMean = mean(correctVec);
    bootAcc = bootstrp(1000, @mean, correctVec);
    ci95 = prctile(bootAcc, [2.5, 97.5]);

    fprintf('Validation Accuracy: %.2f%% (95%% CI: [%.2f%%, %.2f%%])\n', ...
        accMean * 100, ci95(1) * 100, ci95(2) * 100);

    %Selective Accuracy (Accuracy when rejecting low-confidence predictions)
    highConfMask = maxConf >= confThreshold;
    if any(highConfMask)
        selectiveAcc = mean(correctVec(highConfMask));
        coverage = mean(highConfMask);
        fprintf('High-Confidence (>= %.0f%%) Accuracy: %.2f%% (Coverage: %.1f%% of samples)\n', ...
            confThreshold * 100, selectiveAcc * 100, coverage * 100);
    end

    %Package per-sample bounds into a table
    perSampleTable = table(YVal, YPred, maxConf, margin, highConfMask, ...
        'VariableNames', {'TrueLabel', 'PredictedLabel', 'Confidence', 'Margin', 'IsConfident'});
end