function cate = empirical_village_india(folder_path, file_name, out_dir, task_id)
% Classify the largest connected component of one household relation network.
cate = [];
if contains(file_name, 'Relationships', 'IgnoreCase', true) || ...
        contains(file_name, 'all', 'IgnoreCase', true) || ...
        ~contains(file_name, '_HH_', 'IgnoreCase', true)
    return;
end
parts = split(file_name, '_');
rel_type = parts{2};

A_raw = readmatrix(fullfile(folder_path, file_name));
A_raw = double(A_raw > 0);
A_raw = max(A_raw, A_raw');
A_raw = A_raw - diag(diag(A_raw));

bins = conncomp(graph(A_raw));
if isempty(bins), return; end
idx = mode(bins);
A_lcc = A_raw(bins == idx, bins == idx);
N_lcc = size(A_lcc, 1);
if N_lcc < 2 || N_lcc > 200
    return;
end

k_array = sum(A_lcc);
avg_k = mean(k_array);
var_k = var(k_array);
[cate, t1, t2, t3] = f_network_category(A_lcc);

save_name = fullfile(out_dir, sprintf('res_task_%d.mat', task_id));
save(save_name, 'file_name', 'rel_type', 'N_lcc', 'avg_k', 'var_k', 't1', 't2', 't3', 'cate');
fprintf('Task %d: %s, %d nodes, category %g\n', task_id, file_name, N_lcc, cate);
end
