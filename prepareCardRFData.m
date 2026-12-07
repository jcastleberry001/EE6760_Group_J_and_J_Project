function dataStruct = prepareCardRFData(datasetPath, cacheFile)
    if nargin < 2
        cacheFile = 'processedCardRF.mat';
    end

    % Return cached data immediately if it already exists
    if isfile(cacheFile)
        fprintf('Loading preprocessed data from %s...\n', cacheFile);
        loaded = load(cacheFile, 'dataStruct');
        dataStruct = loaded.dataStruct;
        return;
    end

    filePattern = fullfile(datasetPath, '**', '*.mat');
    matFiles = dir(filePattern);
    if isempty(matFiles)
        error('No .mat files found. Please check the datasetPath.');
    end

    fprintf('Found %d files in the CardRF dataset.\n', length(matFiles));
    numFiles = length(matFiles);
    signalLength = 1024;

    XData = zeros(signalLength, 1, 2, numFiles, 'single');
    rawLabels = cell(numFiles, 1);
    validCount = 0;

    for i = 1:numFiles
        currentFile = fullfile(matFiles(i).folder, matFiles(i).name);
        try
            [parentDir, ~] = fileparts(currentFile);
            [~, folderName] = fileparts(parentDir);

            fileData = load(currentFile);
            if isfield(fileData, 'Channel_1') && isfield(fileData.Channel_1, 'Data')
                rfSignal = fileData.Channel_1.Data;
            else
                varNames = fieldnames(fileData);
                rfSignal = fileData.(varNames{1});
            end

            rfSignal = double(rfSignal);
            searchWindowStart = max(1, 4550000 - 10000);
            searchWindowEnd = min(length(rfSignal), 4550000 + 10000);
            searchRegion = abs(rfSignal(searchWindowStart:searchWindowEnd));

            smoothedEnv = movmean(searchRegion, 64);
            [~, peakIdx] = max(smoothedEnv);
            actualStart = searchWindowStart + peakIdx - 1;

            if (actualStart + signalLength - 1) <= length(rfSignal)
                data = rfSignal(actualStart : actualStart + signalLength - 1);
            else
                data = rfSignal(4550000 : 4550000 + signalLength - 1);
            end
            noise = rfSignal(156000 : 156000 + signalLength - 1);

            data  = data / rms(data);
            noise = noise / rms(noise);

            validCount = validCount + 1;
            rawLabels{validCount} = folderName;
            XData(:, 1, 1, validCount) = single(data(:));
            XData(:, 1, 2, validCount) = single(noise(:));

            if mod(i, 50) == 0
                fprintf('Processed %d/%d files...\n', i, numFiles);
            end
        catch ME
            fprintf('Warning: Could not process %s. Error: %s\n', matFiles(i).name, ME.message);
        end
    end

    dataStruct.XData = XData(:, :, :, 1:validCount);
    dataStruct.rawLabels = rawLabels(1:validCount);
    dataStruct.signalLength = signalLength;

    fprintf('Saving preprocessed dataset to %s...\n', cacheFile);
    save(cacheFile, 'dataStruct', '-v7.3');
end