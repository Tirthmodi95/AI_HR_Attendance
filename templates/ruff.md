<div class="card p-3 mb-3">
<h6>🤖 AI Insight</h6>

{% set present = attendance | selectattr('status','equalto','Present') | list | length %}
{% set total = attendance | length %}

{% if total > 0 %}
    {% set percent = (present/total*100) | round(0) %}
{% else %}
    {% set percent = 0 %}
{% endif %}

{% if percent >= 80 %}
<p class="text-success">Excellent Performance ({{percent}}%)</p>
{% elif percent >= 50 %}
<p class="text-warning">Average Performance ({{percent}}%)</p>
{% else %}
<p class="text-danger">Needs Improvement ({{percent}}%)</p>
{% endif %}

</div>