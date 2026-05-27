function [bboxes, prevGray] = detectFrameDiff(frame, prevGray, diffThreshold, minArea, seSize)


    if nargin < 3 || isempty(diffThreshold), diffThreshold = 25;  end
    if nargin < 4 || isempty(minArea),       minArea       = 150; end
    if nargin < 5 || isempty(seSize),        seSize        = 3;   end

    
    if size(frame, 3) == 3
        gimg = rgb2gray(frame);
    else
        gimg = frame;
    end

    
    if isempty(prevGray)
        bboxes   = zeros(0, 4);
        prevGray = gimg;
        return
    end

   
    d = imabsdiff(gimg, prevGray);

    
    bw = d > diffThreshold;

    
    SE = strel('square', seSize);
    bw = imdilate(bw, SE);

    
    CC    = bwconncomp(bw);
    stats = regionprops(CC, 'BoundingBox', 'Area');

    if isempty(stats)
        bboxes = zeros(0, 4);
    else
        keep = [stats.Area] >= minArea;
        if any(keep)
            bboxes = vertcat(stats(keep).BoundingBox);
        else
            bboxes = zeros(0, 4);
        end
    end

    
    prevGray = gimg;
end
