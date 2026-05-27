function saveAnnotatedFrame(frame, bboxesPred, bboxesGT, filename)


    img = frame;

    
    if ~isempty(bboxesGT)
        img = insertShape(img, 'Rectangle', bboxesGT, ...
                          'Color', 'green', 'LineWidth', 1);
    end

    if ~isempty(bboxesPred)
        img = insertShape(img, 'Rectangle', bboxesPred, ...
                          'Color', 'red', 'LineWidth', 1);
    end

    imwrite(img, filename);
end
