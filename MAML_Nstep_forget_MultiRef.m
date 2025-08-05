%% Modified MAML algorithm supporting multi-channel reference
classdef MAML_Nstep_forget_MultiRef
    properties 
        Phi % Initial control filter: [filter_len * num_refs × 1]
    end
    methods 
        function obj = MAML_Nstep_forget_MultiRef(len_c, num_refs)
            % len_c    : length of one control filter (per reference)
            % num_refs: number of reference channels
            obj.Phi = zeros(len_c * num_refs, 1);
        end

        function [obj, Er] = MAML_initial(obj, Fx, Di, mu, lamda, epslon)
    % Fx: [Len_N × num_refs]
    % Di: [Len_N × 1]
    
            [Li, num_refs] = size(Fx);
            
            Fx_flip = flipud(Fx);             % 每列 time-reverse
            Fx_concat = reshape(Fx_flip, [], 1);  % [2*Len_N × 1]
            
            Di = flipud(Di);
        
            e1 = Di(1) - obj.Phi' * Fx_concat;
            Wo = obj.Phi + mu * e1 * Fx_concat;
        
            Grad = zeros(size(obj.Phi));
            for jj = 1:Li
                Fd_stack = [];
                for ch = 1:num_refs
                    Fd_j = [Fx_flip(jj:end, ch); zeros(jj-1, 1)];
                    Fd_stack = [Fd_stack; Fd_j];
                end
                e_j = Di(jj) - Wo' * Fd_stack;
                Grad = Grad + epslon * (mu / Li) * e_j * Fd_stack * (lamda^(jj-1));
                if jj == 1
                    Er = e_j;
                end
            end
        
            obj.Phi = obj.Phi + Grad;
        end
    end
end