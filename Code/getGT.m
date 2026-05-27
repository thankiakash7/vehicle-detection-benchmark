function gt = getGT(gTruth, n)


    gt = gTruth.LabelData.Car{n};

    
    if isa(gt, 'struct')
        gt = gTruth.LabelData.Car{n}.Position;
    end

    
    if isempty(gt)
        gt = zeros(0, 4);
    end
end
