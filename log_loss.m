function stop = log_loss(~, optimValues, state)
%helper function
    global LOSS_LOG;
    stop = false;
    if isequal(state, 'iter')
        LOSS_LOG(end+1) = optimValues.fval;
    end
end