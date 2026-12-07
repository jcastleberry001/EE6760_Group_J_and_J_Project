function [accMean, ci95, perClassCI, perSampleTable] = evaluateMultiClassConfidence(netMulti, XVal, YVal, confThreshold)
    if nargin < 4
        confThreshold = 0.75; % Threshold to flag confident vs. ambiguous predictions
    end

    % Get predicted labels and full N-by-numClasses softmax probability matrix
    [YPred, scores] = classify(netMulti, XVal);
    classNames = categories(YVal);
    numClasses = numel(classNames);

    %Overall Validation Accuracy + 95% Clopper-Pearson & Bootstrap CIs
    correctVec = (YPred == YVal);
    nTotal = numel(correctVec);
    nCorrect = sum(correctVec);
    [accMean, ci95] = binofit(nCorrect, nTotal, 0.05); % Exact 95% binomial CI

    fprintf('\n--- Stage 2 Multi-Class Confidence Summary ---\n');
    fprintf('Overall Accuracy: %.2f%% (95%% CI: [%.2f%%, %.2f%%])\n', ...
        accMean * 100, ci95(1) * 100, ci95(2) * 100);

    %Per-Class Accuracy & 95% Confidence Intervals
    classAcc = zeros(numClasses, 1);
    ciLower  = zeros(numClasses, 1);
    ciUpper  = zeros(numClasses, 1);
    support  = zeros(numClasses, 1);

    for c = 1:numClasses
        idx = (YVal == classNames{c});
        support(c) = sum(idx);
        if support(c) > 0
            [classAcc(c), ci] = binofit(sum(correctVec(idx)), support(c), 0.05);
            ciLower(c) = ci(1);
            ciUpper(c) = ci(2);
        else
            classAcc(c) = NaN; ciLower(c) = NaN; ciUpper(c) = NaN;
        end
    end

    perClassCI = table(string(classNames), support, classAcc * 100, ciLower * 100, ciUpper * 100, ...
        'VariableNames', {'Class', 'Samples', 'AccuracyPct', 'CI95_LowerPct', 'CI95_UpperPct'});

    %Per-Sample Confidence Score, Top-2 Margin, and Top-2 Runner-Up Class
    [sortedScores, sortedIdx] = sort(scores, 2, 'descend');
    top1Conf   = sortedScores(:, 1);
    top2Margin = sortedScores(:, 1) - sortedScores(:, 2);
    runnerUp   = categorical(classNames(sortedIdx(:, 2)));
    isConfident = top1Conf >= confThreshold;

    if any(isConfident)
        selAcc = mean(correctVec(isConfident));
        fprintf('High-Confidence (>= %.0f%%) Accuracy: %.2f%% (Coverage: %.1f%% of samples)\n', ...
            confThreshold * 100, selAcc * 100, mean(isConfident) * 100);
    end

    perSampleTable = table(YVal, YPred, top1Conf, top2Margin, runnerUp, isConfident, ...
        'VariableNames', {'TrueLabel', 'PredictedLabel', 'Confidence', 'Top2Margin', 'RunnerUpClass', 'IsConfident'});
end