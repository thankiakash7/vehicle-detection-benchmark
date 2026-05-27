function bboxes = detectThreshold(frame, threshold, minArea, seSize)


    if nargin < 2 || isempty(threshold), threshold = 150; end
    if nargin < 3 || isempty(minArea),   minArea   = 250; end
    if nargin < 4 || isempty(seSize),    seSize    = 5;   end

    
    if size(frame, 3) == 3
        gimg = rgb2gray(frame);
    else
        gimg = frame;
    end

    
    bimg = gimg > threshold;

    
    SE   = strel('square', seSize);
    mimg = imdilate(bimg, SE);

    
    CC    = bwconncomp(mimg);
    stats = regionprops(CC, 'BoundingBox', 'Area');

    if isempty(stats)
        bboxes = zeros(0, 4);
        return
    end

    keep = [stats.Area] >= minArea;
    if ~any(keep)
        bboxes = zeros(0, 4);
        return
    end

    bboxes = vertcat(stats(keep).BoundingBox);   % Mx4 [x y w h], 1-indexed
end
