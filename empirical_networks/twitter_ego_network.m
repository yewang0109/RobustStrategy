function cate = twitter_ego_network(folder_path, file_name, out_dir, task_id)
% Classify one Twitter network with the ego (central user).
cate = [];
rel_type = 'Twitter_Ego';
edges = readmatrix(fullfile(folder_path, file_name), 'FileType', 'text');
unique_alters = unique(edges(:));
N_alters = numel(unique_alters);
N_total = N_alters + 1;
if N_total < 2 || N_total > 200
    return;
end

[~, u] = ismember(edges(:,1), unique_alters);
[~, v] = ismember(edges(:,2), unique_alters);
A = full(sparse(u, v, 1, N_total, N_total));
A = double(A > 0);
A = max(A, A');

% Connect the ego to every alter in the edge list.
A(1:N_alters, N_total) = 1;
A(N_total, 1:N_alters) = 1;
A = A - diag(diag(A));

k_array = sum(A);
avg_k = mean(k_array);
var_k = var(k_array);
[cate, t1, t2, t3] = f_network_category(A);

save_name = fullfile(out_dir, sprintf('res_task_%d.mat', task_id));
save(save_name, 'file_name', 'rel_type', 'N_total', 'avg_k', 'var_k', 't1', 't2', 't3', 'cate');
fprintf('Task %d: %s, %d nodes, category %g\n', task_id, file_name, N_total, cate);
end
