%% runProject.m
% Top-level script to benchmark four car detectors on a traffic video.
%
% This script loads the video and ground truth data, runs the detectors
% frame-by-frame, and calculates mean precision, recall, and F1 scores 
% (IoU >= 0.5) as outlined in the lab brief. It outputs a results table, 
% saves the metrics to results.mat, and generates annotated figures.
%
% Detectors evaluated:
%   1. Threshold (Lab 2)
%   2. GMM background subtraction (Lab 3)
%   3. Frame-differencing (the required custom addition)
%   4. YOLOv4 (Lab 4)
%
% Additional features and analysis:
%   * Performance metrics: Tracks runtime (ms/frame) and per-frame F1 stability.
%   * Robustness checks: Calculates alternative F1 aggregations and runs a 
%     bias check to account for empty frames.
%   * Parameter ablation: Sweeps through threshold parameters to quantitatively 
%     justify the chosen defaults.
%   * Failure analysis: Automatically isolates and saves annotated images of 
%     the worst-performing frames for each detector.
%
% Dependencies: Image Processing and Computer Vision Toolboxes. The YOLOv4 
% add-on is optional (the script safely logs NaNs if it is missing).
clear; close all; clc;


cfg.videoFile      = 'traffic.mj2';
cfg.gtFile         = 'export_ground_truth.mat';
cfg.iouThreshold   = 0.5;          
cfg.figureDir      = 'figures';    
cfg.exemplarFrames = [5, 30, 60, 90];


cfg.threshold.gray    = 150;
cfg.threshold.minArea = 250;
cfg.threshold.seSize  = 5;


cfg.gmm.numTrainingFrames = 5;
cfg.gmm.initialVariance   = 30 * 30;
cfg.gmm.minBlobArea       = 250;


cfg.fd.diffThreshold = 25;
cfg.fd.minArea       = 150;
cfg.fd.seSize        = 3;


cfg.yolo.modelName = 'tiny-yolov4-coco';
cfg.yolo.confThr   = 0.5;

[~, ~] = mkdir('figures');


fprintf('Loading ground truth ... ');
S = load(cfg.gtFile);            
gTruth = S.gTruth;
fprintf('done.\n');

vid     = VideoReader(cfg.videoFile);

try
    nFrames = vid.NumFrames;
catch
    warning('runProject:numFrames', ...
        'vid.NumFrames failed; counting frames via hasFrame loop (slower).');
    tmp = VideoReader(cfg.videoFile);
    nFrames = 0;
    while hasFrame(tmp), readFrame(tmp); nFrames = nFrames + 1; end
    clear tmp;
    vid.CurrentTime = 0;   % rewind after counting
end
fprintf('Video %s: %dx%d, %d frames @ %.1f fps.\n', ...
        cfg.videoFile, vid.Width, vid.Height, nFrames, vid.FrameRate);


fgDetector = vision.ForegroundDetector( ...
    'NumTrainingFrames', cfg.gmm.numTrainingFrames, ...
    'InitialVariance',   cfg.gmm.initialVariance);

blobAnalyser = vision.BlobAnalysis( ...
    'CentroidOutputPort',     false, ...
    'AreaOutputPort',         false, ...
    'BoundingBoxOutputPort',  true, ...
    'MinimumBlobAreaSource',  'Property', ...
    'MinimumBlobArea',        cfg.gmm.minBlobArea);

yoloAvailable = false;
try
    yoloDetector  = yolov4ObjectDetector(cfg.yolo.modelName);
    yoloAvailable = true;
catch ME

    warning('runProject:noYOLO', ...
            ['YOLOv4 unavailable (%s). YOLO rows in the results ' ...
             'table will show NaN for all computed metrics.'], ME.message);
end
yoloMetricsValid = yoloAvailable;   

prevGray = [];   


detectorNames = {'Threshold', 'GMM', 'FrameDiff', 'YOLOv4'};
nDet          = numel(detectorNames);

perFrameP = ones(nDet,  nFrames);
perFrameR = ones(nDet,  nFrames);
runtimeMs = zeros(nDet, nFrames);   


allDetections = cell(nDet, nFrames);
allGT         = cell(1,    nFrames);


exemplarStore = repmat(struct('bb', []), nDet, numel(cfg.exemplarFrames));


fprintf('\nRunning detectors over %d frames ...\n', nFrames);
vid.CurrentTime = 0;
n = 0;

while hasFrame(vid)
    n = n + 1;
    frame = readFrame(vid);

    gtBoxes = getGT(gTruth, n);
    allGT{n} = gtBoxes;

    
    t = tic;
    bb1 = detectThreshold(frame, cfg.threshold.gray, ...
                          cfg.threshold.minArea, cfg.threshold.seSize);
    runtimeMs(1, n) = toc(t) * 1000;

    
    t = tic;
    fgMask = step(fgDetector,   frame);
    bb2    = step(blobAnalyser, fgMask);
    bb2    = double(bb2);
    runtimeMs(2, n) = toc(t) * 1000;

    
    t = tic;
    [bb3, prevGray] = detectFrameDiff(frame, prevGray, ...
                          cfg.fd.diffThreshold, cfg.fd.minArea, cfg.fd.seSize);
    runtimeMs(3, n) = toc(t) * 1000;

    
    t = tic;
    if yoloAvailable
        [bb4, ~, labels] = detect(yoloDetector, frame, ...
                                  'Threshold', cfg.yolo.confThr);
        if ~isempty(bb4)
            bb4 = bb4(labels == 'car', :);
        end
        runtimeMs(4, n) = toc(t) * 1000;
    else
        bb4 = zeros(0, 4);
        runtimeMs(4, n) = NaN;   
    end

    
    [perFrameP(1, n), perFrameR(1, n)] = bboxPrecisionRecall(bb1, gtBoxes, cfg.iouThreshold);
    [perFrameP(2, n), perFrameR(2, n)] = bboxPrecisionRecall(bb2, gtBoxes, cfg.iouThreshold);
    [perFrameP(3, n), perFrameR(3, n)] = bboxPrecisionRecall(bb3, gtBoxes, cfg.iouThreshold);
    [perFrameP(4, n), perFrameR(4, n)] = bboxPrecisionRecall(bb4, gtBoxes, cfg.iouThreshold);

    allDetections{1, n} = bb1;
    allDetections{2, n} = bb2;
    allDetections{3, n} = bb3;
    allDetections{4, n} = bb4;

    
    e = find(cfg.exemplarFrames == n, 1);
    if ~isempty(e)
        exemplarStore(1, e).bb = bb1;
        exemplarStore(2, e).bb = bb2;
        exemplarStore(3, e).bb = bb3;
        exemplarStore(4, e).bb = bb4;
        exemplarStore(1, e).gt = gtBoxes;
        exemplarStore(1, e).frame = frame;
    end

    if mod(n, 20) == 0
        fprintf('  frame %3d / %d done\n', n, nFrames);
    end
end
fprintf('Detection loop finished.\n\n');


results = struct();


fprintf('Detector      P (mean)  R (mean)  F1 (har)  F1std    F1perF  F1glob   ms/frame\n');
fprintf('%s\n', repmat('-', 1, 82));

for d = 1:nDet
    [P, R, F1har] = aggregateMetrics(perFrameP(d, :), perFrameR(d, :));

    
    perF1  = perFrameF1(perFrameP(d, :), perFrameR(d, :));
    F1std  = std(perF1);
    F1perF = mean(perF1);

    
    [TPg, FPg, FNg] = globalTPFPFN( ...
        allDetections(d, :), allGT, cfg.iouThreshold);
    Pg     = TPg / max(TPg + FPg, 1);
    Rg     = TPg / max(TPg + FNg, 1);
    F1glob = 2 * Pg * Rg / max(Pg + Rg, eps);

    
    msMean = mean(runtimeMs(d, :), 'omitnan');



    isYolo    = strcmp(detectorNames{d}, 'YOLOv4');
    maskValid = ~isYolo || yoloMetricsValid;

    if maskValid
        results.(detectorNames{d}) = struct( ...
            'precision',    P, ...
            'recall',       R, ...
            'f1',           F1har, ...
            'f1Std',        F1std, ...
            'f1PerFrame',   F1perF, ...
            'f1Global',     F1glob, ...
            'globalTP',     TPg, ...
            'globalFP',     FPg, ...
            'globalFN',     FNg, ...
            'msPerFrame',   msMean, ...
            'metricsValid', true, ...
            'perFrameP',    perFrameP(d, :), ...
            'perFrameR',    perFrameR(d, :), ...
            'perFrameF1',   perF1, ...
            'perFrameMs',   runtimeMs(d, :));
        fprintf('%-12s  %7.4f   %7.4f   %7.4f   %5.3f   %6.3f  %6.3f   %7.3f\n', ...
                detectorNames{d}, P, R, F1har, F1std, F1perF, F1glob, msMean);
    else
       
        
        results.(detectorNames{d}) = struct( ...
            'precision',    NaN, ...
            'recall',       NaN, ...
            'f1',           NaN, ...
            'f1Std',        NaN, ...
            'f1PerFrame',   NaN, ...
            'f1Global',     NaN, ...
            'globalTP',     NaN, ...
            'globalFP',     NaN, ...
            'globalFN',     NaN, ...
            'msPerFrame',   NaN, ...
            'metricsValid', false, ...
            'perFrameP',    perFrameP(d, :), ...
            'perFrameR',    perFrameR(d, :), ...
            'perFrameF1',   perF1, ...
            'perFrameMs',   runtimeMs(d, :));
        fprintf('%-12s  %7s   %7s   %7s   %5s   %6s  %6s   %7s\n', ...
                detectorNames{d}, 'NaN','NaN','NaN','NaN','NaN','NaN','NaN');
        fprintf('             (YOLOv4 add-on not installed -- see warning above)\n');
    end
end
fprintf('\n');


hasCar = cellfun(@(g) ~isempty(g), allGT);
fprintf('Bias check (mean over the %d/%d frames that contain >=1 GT car):\n', ...
        sum(hasCar), nFrames);
for d = 1:nDet
    P_car = mean(perFrameP(d, hasCar));
    R_car = mean(perFrameR(d, hasCar));
    fprintf('  %-10s  P_car=%.4f (vs %.4f all)   R_car=%.4f (vs %.4f all)\n', ...
        detectorNames{d}, P_car, results.(detectorNames{d}).precision, ...
                          R_car, results.(detectorNames{d}).recall);
end
fprintf('\n');

save('results.mat', 'results', 'cfg', 'detectorNames');
fprintf('Saved aggregated metrics to results.mat\n');


fprintf('\nWriting qualitative figures to %s/ ...\n', cfg.figureDir);
for e = 1:numel(cfg.exemplarFrames)
    n   = cfg.exemplarFrames(e);
    f   = exemplarStore(1, e).frame;
    gt  = exemplarStore(1, e).gt;
    if isempty(f), continue, end
    for d = 1:nDet
        bb = exemplarStore(d, e).bb;
        outname = fullfile(cfg.figureDir, ...
            sprintf('%s_f%03d.png', detectorNames{d}, n));
        saveAnnotatedFrame(f, bb, gt, outname);
    end
end
fprintf('Done.\n');


F1s = arrayfun(@(d) results.(detectorNames{d}).f1, 1:nDet);
fH  = figure('Visible','off');
bar(F1s);
set(gca, 'XTickLabel', detectorNames);
ylabel('F1 score');
ylim([0, 1]);
title(sprintf('Per-detector F1 (IoU \\geq %.2f)', cfg.iouThreshold));
grid on;
saveas(fH, fullfile(cfg.figureDir, 'f1_bar.png'));
close(fH);


fprintf('\n--- Parameter ablation sweep ---\n');


vid2 = VideoReader(cfg.videoFile);


grayVals   = [130, 150, 170];   % intensity threshold (detector 1)
diffVals   = [10,  25,  50];    % difference threshold (detector 3)

nGray = numel(grayVals);
nDiff = numel(diffVals);

ablF1_gray = zeros(1, nGray);
ablF1_diff = zeros(1, nDiff);


for gi = 1:nGray
    pBuf = ones(1, nFrames);
    rBuf = ones(1, nFrames);
    vid2.CurrentTime = 0;
    k = 0;
    while hasFrame(vid2)
        k = k + 1;
        frm = readFrame(vid2);
        gt  = getGT(gTruth, k);
        bb  = detectThreshold(frm, grayVals(gi), ...
                              cfg.threshold.minArea, cfg.threshold.seSize);
        [pBuf(k), rBuf(k)] = bboxPrecisionRecall(bb, gt, cfg.iouThreshold);
    end
    [~, ~, ablF1_gray(gi)] = aggregateMetrics(pBuf, rBuf);
    fprintf('  Threshold gray=%3d  ->  F1 = %.4f\n', grayVals(gi), ablF1_gray(gi));
end


for di = 1:nDiff
    pBuf   = ones(1, nFrames);
    rBuf   = ones(1, nFrames);
    pgPrev = [];
    vid2.CurrentTime = 0;
    k = 0;
    while hasFrame(vid2)
        k = k + 1;
        frm = readFrame(vid2);
        gt  = getGT(gTruth, k);
        [bb, pgPrev] = detectFrameDiff(frm, pgPrev, diffVals(di), ...
                                       cfg.fd.minArea, cfg.fd.seSize);
        [pBuf(k), rBuf(k)] = bboxPrecisionRecall(bb, gt, cfg.iouThreshold);
    end
    [~, ~, ablF1_diff(di)] = aggregateMetrics(pBuf, rBuf);
    fprintf('  FrameDiff diff=%3d  ->  F1 = %.4f\n', diffVals(di), ablF1_diff(di));
end


fA = figure('Visible', 'off');
subplot(1, 2, 1);
bar(grayVals, ablF1_gray, 0.5);
xlabel('Gray threshold');  ylabel('F1');
ylim([0, 1]);  title('Threshold detector');
grid on;
subplot(1, 2, 2);
bar(diffVals, ablF1_diff, 0.5);
xlabel('Diff threshold');  ylabel('F1');
ylim([0, 1]);  title('Frame differencing');
grid on;
% sgtitle was introduced in R2018b; use a plain title on older versions.
if exist('sgtitle', 'builtin') || exist('sgtitle', 'file')
    sgtitle('Parameter ablation (IoU \geq 0.5)');
else
    annotation('textbox', [0.3 0.95 0.4 0.04], ...
        'String', 'Parameter ablation (IoU >= 0.5)', ...
        'EdgeColor', 'none', 'HorizontalAlignment', 'center');
end
saveas(fA, fullfile(cfg.figureDir, 'ablation.png'));
close(fA);
fprintf('Ablation chart saved to %s/ablation.png\n', cfg.figureDir);


fprintf('\n--- Failure-case analysis (5 worst frames per detector) ---\n');

failDir = fullfile(cfg.figureDir, 'failures');
if ~exist(failDir, 'dir'), mkdir(failDir); end

nWorst = 5;


vid3 = VideoReader(cfg.videoFile);
vid3.CurrentTime = 0;
frameCache = cell(1, nFrames);
for k = 1:nFrames
    frameCache{k} = readFrame(vid3);
end

for d = 1:nDet
   
    perF1_d = results.(detectorNames{d}).perFrameF1;
    candidateMask = cellfun(@(g) size(g,1) > 0, allGT);
    candidateF1   = perF1_d;
    candidateF1(~candidateMask) = Inf;   % exclude empty-GT frames

    [~, sortIdx] = sort(candidateF1, 'ascend');
    worstIdx = sortIdx(1:min(nWorst, sum(candidateMask)));

    fprintf('\n  %s -- worst %d frames:\n', detectorNames{d}, numel(worstIdx));
    fprintf('    %-8s  %-6s  %-8s  %-10s  %s\n', ...
            'Frame', 'F1', '#GT cars', '#Detections', 'Likely cause');

    for wi = 1:numel(worstIdx)
        fn    = worstIdx(wi);
        f1val = perF1_d(fn);
        nGT   = size(allGT{fn}, 1);
        nDets = size(allDetections{d, fn}, 1);

        % Heuristic cause classification.
        if nDets == 0 && nGT > 0
            cause = 'all cars missed (FN only)';
        elseif nDets > 3 * max(nGT, 1)
            cause = 'severe over-detection (FP dominated)';
        elseif nDets > nGT
            cause = 'over-detection with some misses';
        elseif nGT > 3
            cause = 'dense traffic, partial recall';
        else
            cause = 'poor localisation / IoU < 0.5';
        end

        fprintf('    %-8d  %6.3f  %-8d  %-10d  %s\n', ...
                fn, f1val, nGT, nDets, cause);

        % Save annotated failure frame.
        outName = fullfile(failDir, ...
            sprintf('%s_failure_f%03d.png', detectorNames{d}, fn));
        saveAnnotatedFrame(frameCache{fn}, allDetections{d, fn}, ...
                           allGT{fn}, outName);
    end
end
fprintf('\nFailure frames saved to %s/\n', failDir);

fprintf('\nrunProject.m finished.\n');


function f = perFrameF1(perP, perR)
    %PERFRAMEF1  Element-wise harmonic mean of two equal-length vectors.
    f      = zeros(size(perP));
    valid  = (perP + perR) > 0;
    f(valid) = 2 * perP(valid) .* perR(valid) ./ (perP(valid) + perR(valid));
end

function [TP, FP, FN] = globalTPFPFN(detsCell, gtCell, iouThr)
    %GLOBALTPFPFN  Aggregate TP/FP/FN over the whole video using the same
    %             greedy IoU matcher that bboxPrecisionRecall uses.
    TP = 0; FP = 0; FN = 0;
    for k = 1:numel(detsCell)
        dets = detsCell{k}; gts = gtCell{k};
        nD = size(dets, 1); nG = size(gts, 1);
        if nD == 0 && nG == 0, continue, end
        if nG == 0, FP = FP + nD; continue, end
        if nD == 0, FN = FN + nG; continue, end

        matched = false(1, nG); tp = 0;
        for i = 1:nD
            best = -1; bestV = iouThr;
            for j = 1:nG
                if matched(j), continue, end
                a = dets(i,:); b = gts(j,:);
                xi1 = max(a(1), b(1)); yi1 = max(a(2), b(2));
                xi2 = min(a(1)+a(3), b(1)+b(3));
                yi2 = min(a(2)+a(4), b(2)+b(4));
                iw  = max(0, xi2 - xi1); ih = max(0, yi2 - yi1);
                inter = iw * ih;
                u = a(3)*a(4) + b(3)*b(4) - inter;
                if u > 0
                    v = inter / u;
                    if v >= bestV, bestV = v; best = j; end
                end
            end
            if best > 0, matched(best) = true; tp = tp + 1; end
        end
        TP = TP + tp;
        FP = FP + (nD - tp);
        FN = FN + sum(~matched);
    end
end
