function cate = twitter_nonego_network(folder_path, file_name, out_dir, task_id)
% Classify the largest connected component after removing the ego (central user).
cate = [];
rel_type = 'Twitter_NonEgo';
edges = readmatrix(fullfile(folder_path, file_name), 'FileType', 'text');
if isempty(edges), return; end

unique_nodes = unique(edges(:));
n_raw = numel(unique_nodes);
[~, u] = ismember(edges(:,1), unique_nodes);
[~, v] = ismember(edges(:,2), unique_nodes);
A_raw = sparse(u, v, 1, n_raw, n_raw);
A_raw = max(A_raw, A_raw');
A_raw(1:n_raw+1:end) = 0;
A_raw = double(A_raw > 0);

bins = conncomp(graph(A_raw));
idx = mode(bins);
A = A_raw(bins == idx, bins == idx);
N_total = size(A, 1);
if N_total < 3 || N_total > 200
    return;
end
A = full(A);

k_array = sum(A);
avg_k = mean(k_array);
var_k = var(k_array);
[cate, t1, t2, t3] = f_network_category(A);

save_name = fullfile(out_dir, sprintf('res_task_%d.mat', task_id));
save(save_name, 'file_name', 'rel_type', 'N_total', 'avg_k', 'var_k', 't1', 't2', 't3', 'cate');
fprintf('Task %d: %s, %d nodes, category %g\n', task_id, file_name, N_total, cate);
end
