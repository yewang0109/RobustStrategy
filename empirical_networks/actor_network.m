function cate = actor_network(indicator, labels, edges, out_dir, task_id)
% Classify the largest connected component of one IMDB-BINARY graph.
cate = [];
node_indices = find(indicator == task_id);
n_raw = numel(node_indices);
if n_raw < 3 || size(edges, 2) < 2
    return;
end

% Map the global endpoints to node indices within this graph.
[in_graph_u, u] = ismember(edges(:,1), node_indices);
[in_graph_v, v] = ismember(edges(:,2), node_indices);
keep = in_graph_u & in_graph_v;
A_raw = sparse(u(keep), v(keep), ones(nnz(keep), 1), n_raw, n_raw);
A_raw = max(A_raw, A_raw');
A_raw = A_raw - diag(diag(A_raw));
A_raw = double(A_raw > 0);

bins = conncomp(graph(A_raw));
idx = mode(bins);
A = A_raw(bins == idx, bins == idx);
N_total = size(A, 1);
if N_total < 3 || N_total > 200
    return;
end
A = full(A);

file_name = sprintf('Graph_%d', task_id);
rel_type = 'IMDB_Actor';
graph_label = labels(task_id);

k_array = sum(A);
avg_k = mean(k_array);
var_k = var(k_array);
[cate, t1, t2, t3] = f_network_category(A);

save_name = fullfile(out_dir, sprintf('res_task_%d.mat', task_id));
save(save_name, 'file_name', 'rel_type', 'graph_label', 'N_total', 'avg_k', 'var_k', 't1', 't2', 't3', 'cate');
fprintf('Task %d: %s, %d nodes, category %g\n', task_id, file_name, N_total, cate);
end
