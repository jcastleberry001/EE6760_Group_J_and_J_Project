function XOut = addAWGN(XIn, targetSNR, seed)
    XOut = XIn;
    % Skip AWGN if targetSNR is Inf, NaN, or empty
    if isempty(targetSNR) || isinf(targetSNR) || isnan(targetSNR)
        return;
    end

    if nargin >= 3 && ~isempty(seed)
        rng(seed); % Ensures reproducible noise across runs
    end

    numSamples = size(XIn, 4);
    for idx = 1:numSamples
        sig = double(XIn(:, 1, 1, idx));
        XOut(:, 1, 1, idx) = single(awgn(sig, targetSNR, 'measured'));
    end
end