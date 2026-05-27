function [meanP, meanR, F1, perFrameP, perFrameR] = aggregateMetrics(perFrameP, perFrameR)


    perFrameP = perFrameP(:);
    perFrameR = perFrameR(:);

    meanP = mean(perFrameP);
    meanR = mean(perFrameR);

    
    if (meanP + meanR) == 0
        F1 = 0;
    else
        F1 = 2 * meanP * meanR / (meanP + meanR);
    end
end
